"""Run one ShiftDispatch offline GRPO round on a single H200 via Modal.

Stages, in order: build the verified 420-row corpus (CPU), serve the merged SFT checkpoint
with vLLM and write pass@8-filtered prompt/completions/rewards rows, then train with
Halo grpo/offline from the on-volume merged checkpoint. Artifacts land on the Stage-1
volume under /artifacts/grpo/round1. No step touches the network at runtime.

    modal run competition/infra/modal_grpo_round.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

import modal

RUN_ID = "20261208T181405Z-c6dc510d-62b1bba7"
VOLUME_NAME = "shiftdispatch-sft-artifacts"
MERGED_DIR = Path(f"/artifacts/runs/{RUN_ID}/merged")
ROUND_DIR = Path("/artifacts/grpo/round1")
CORPUS_DIR = ROUND_DIR / "corpus"
RLVR_DIR = ROUND_DIR / "rlvr"
CHECKPOINT_DIR = ROUND_DIR / "checkpoints"

HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VLLM_IMAGE = "vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9"
REMOTE = Path("/opt/shift")
CFG = Path("competition/infra/offline-grpo-ministral3-8b-shiftdispatch.yaml")

STAGED_FILES = (
    CFG,
    Path("data-generation/shiftdispatch/build_sft_fixtures.py"),
    Path("data-generation/shiftdispatch/check_leakage.py"),
    Path("data-generation/shiftdispatch/expand_sft_corpus.py"),
    Path("data-generation/shiftdispatch/generate_and_filter_shiftdispatch.py"),
    Path("data-generation/shiftdispatch/dev_manifest.json"),
    Path("data-generation/shiftdispatch/eval_manifest.json"),
    Path("competition/evaluation/shift_dispatch_scorer.py"),
    Path("competition/evaluation/shift_dispatch_output.schema.json"),
    Path("competition/evaluation/system_message.txt"),
    Path("competition/sources/manifest.json"),
    Path("competition/sources/federal/epa_section_608_certification.txt"),
    Path("competition/sources/federal/epa_section_608_types.txt"),
    Path("competition/sources/employer/fictional_refrigeration_authorization.txt"),
    Path("competition/sources/employer/fictional_dispatch_window.txt"),
    Path("competition/sources/employer/fictional_parts_policy.txt"),
)

MODEL_NAME = "shiftdispatch-sft"
VLLM_PORT = 8000
HEALTH_TIMEOUT_SECONDS = 900
CONCURRENCY = 32
ROLLOUT_TIMEOUT_SECONDS = 900
GRPO_VARIANTS = 1

app = modal.App("shiftdispatch-h200-grpo-round1")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _base_files(sdk_image):
    for path in STAGED_FILES:
        sdk_image = sdk_image.add_local_file(path, str(REMOTE / path), copy=True)
    return sdk_image


halo_image = _base_files(
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(REMOTE),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "HALO_DATA_ROOT": "/tmp/halo-grpo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

vllm_image = _base_files(
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("httpx", "jsonschema==4.26.0")
    .env({"PYTHONPATH": str(REMOTE)})
)


def _run(command, *, timeout=None, log_path=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"$ {' '.join(command)}\n{result.stdout}\n{result.stderr}", encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stdout}\n{result.stderr}"
        )
    return result.stdout


@app.function(
    image=halo_image,
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/artifacts": vol},
    block_network=True,
)
def build_cases() -> dict:
    # Renamed family variants, not the raw SFT corpus: the model passes its own training
    # prompts near-perfectly, so the Goldilocks signal lives on the renamed surfaces.
    shutil.rmtree(CORPUS_DIR, ignore_errors=True)
    _run(
        [
            sys.executable,
            str(REMOTE / "data-generation/shiftdispatch/expand_sft_corpus.py"),
            "--variants",
            str(GRPO_VARIANTS),
            "--output-dir",
            str(CORPUS_DIR),
        ],
        log_path=ROUND_DIR / "build_cases.log",
    )
    vol.commit()
    return {"corpus": str(CORPUS_DIR / "fixtures.jsonl")}


@app.function(
    image=vllm_image,
    gpu="H200",
    memory=65536,
    timeout=21600,
    volumes={"/artifacts": vol},
    block_network=True,
)
def rollout_and_filter() -> dict:
    generator = [
        sys.executable,
        str(REMOTE / "data-generation/shiftdispatch/generate_and_filter_shiftdispatch.py"),
        "--cases",
        str(CORPUS_DIR / "fixtures.jsonl"),
        "--vllm-endpoint",
        f"http://127.0.0.1:{VLLM_PORT}/v1",
        "--model",
        MODEL_NAME,
        "--concurrency",
        str(CONCURRENCY),
        "--timeout",
        str(ROLLOUT_TIMEOUT_SECONDS),
        "--out-dir",
        str(RLVR_DIR),
    ]
    _run(generator + ["--dry-run"], log_path=ROUND_DIR / "generator_dry_run.log")

    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            str(MERGED_DIR),
            "--served-model-name",
            MODEL_NAME,
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
            "--port",
            str(VLLM_PORT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    server_log = ROUND_DIR / "vllm_server.log"
    server_log.parent.mkdir(parents=True, exist_ok=True)
    import time  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    healthy = False
    while time.monotonic() < deadline:
        if server.poll() is not None:
            server_log.write_text(server.stdout.read(), encoding="utf-8")
            raise RuntimeError("vLLM server exited before becoming healthy")
        try:
            if httpx.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5).status_code == 200:
                healthy = True
                break
        except httpx.HTTPError:
            pass
        time.sleep(5)
    if not healthy:
        server.terminate()
        server_log.write_text(server.stdout.read(), encoding="utf-8")
        raise RuntimeError("vLLM server never became healthy")

    try:
        _run(generator, timeout=20000, log_path=ROUND_DIR / "generator.log")
    finally:
        server.terminate()
        try:
            server.wait(timeout=180)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=60)
        server_log.write_text(server.stdout.read(), encoding="utf-8")
    vol.commit()
    return {"offline_dataset": str(RLVR_DIR / "shiftdispatch_grpo_offline.jsonl")}


@app.function(
    image=halo_image,
    gpu="H200",
    memory=65536,
    timeout=21600,
    volumes={"/artifacts": vol},
    block_network=True,
)
def train() -> dict:
    # `dataset` accepts a list in the config schema, so the CLI cannot cast it from a string:
    # write the run's paths into a runtime copy of the YAML instead of overriding them.
    staged = (REMOTE / CFG).read_text(encoding="utf-8")
    dataset_line = next(line for line in staged.splitlines() if line.startswith("dataset:"))
    runtime_yaml = ROUND_DIR / "runtime_grpo.yaml"
    runtime_yaml.parent.mkdir(parents=True, exist_ok=True)
    runtime_yaml.write_text(
        staged.replace(dataset_line, f"dataset: {RLVR_DIR / 'shiftdispatch_grpo_offline.jsonl'}"),
        encoding="utf-8",
    )
    report_path = RLVR_DIR / "rlvr_filter_report.json"
    if report_path.is_file():
        sys.stdout.write(f"filter_report\n{report_path.read_text(encoding='utf-8')}\n")
    _run(
        [
            "halo",
            "launch",
            "grpo/offline",
            str(runtime_yaml),
            f"--model_name_or_path={MERGED_DIR}",
            f"--output_dir={CHECKPOINT_DIR}",
            "--report_to=none",
        ],
        timeout=20000,
        log_path=ROUND_DIR / "train.log",
    )
    vol.commit()
    return {"checkpoints": str(CHECKPOINT_DIR)}


@app.local_entrypoint()
def main(stage: str = "all"):
    stages = {"build", "rollout", "train"}
    selected = stages if stage == "all" else {stage}
    unknown = selected - stages
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; pick from {sorted(stages)} or all")
    if "build" in selected:
        sys.stdout.write("[1/3] building verified case corpus (CPU)...\n")
        sys.stdout.write(f"{build_cases.remote()}\n")
    if "rollout" in selected:
        sys.stdout.write("[2/3] serving SFT checkpoint and filtering rollouts (H200)...\n")
        sys.stdout.write(f"{rollout_and_filter.remote()}\n")
    if "train" in selected:
        sys.stdout.write("[3/3] training offline GRPO (H200)...\n")
        sys.stdout.write(f"{train.remote()}\n")
    sys.stdout.write(f"GRPO_ROUND_COMPLETE output={ROUND_DIR}\n")
