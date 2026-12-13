"""Run a ShiftDispatch SFT round on the expanded corpus via Modal: expand, train + merge, dev-eval.

Round 2 of the ft-mistral track: grow the verified corpus with renamed family variants
(expand_sft_corpus.py, 420 -> ~2,100 rows), retrain the language-only LoRA from the pinned base
snapshot, merge to a standalone BF16 checkpoint, and gate on the frozen dev manifest (60 cases x
seeds 17/43/101). Everything lands under /artifacts/sft_round2 on the Stage-1 volume; the sealed
manifest is never read.

    modal run competition/infra/modal_sft_round2.py                  # all three stages
    modal run competition/infra/modal_sft_round2.py --stage eval     # resume after a stage
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import modal

VOLUME_NAME = "shiftdispatch-sft-artifacts"
REMOTE = Path("/opt/shift")
HALO_SNAPSHOT = Path("/opt/shift-base-model")
ROUND_ROOT = Path("/artifacts/sft_round2")
CORPUS_DIR = ROUND_ROOT / "corpus"
CHECKPOINT_DIR = ROUND_ROOT / "checkpoints"
MERGED_DIR = ROUND_ROOT / "merged"
DEV_EVAL_DIR = ROUND_ROOT / "dev_eval"
TOKENIZER_SOURCE = Path("/artifacts/heldout_evals/local-artifacts/ministral-tokenizer")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VLLM_IMAGE = "vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
PREFETCH = Path("competition/infra/prefetch_h200_snapshot.py")
SFT_CFG = Path("competition/infra/sft_shiftdispatch.yaml")
VARIANTS = 4
SEEDS = ("17", "43", "101")
DEV_GATE_SUCCESSES = 165
DEV_GATE_COMPLETIONS = 180
GPU = "H200"

HALO_STAGED = (
    PREFETCH,
    SFT_CFG,
    Path("data-generation/shiftdispatch/build_sft_fixtures.py"),
    Path("data-generation/shiftdispatch/check_leakage.py"),
    Path("data-generation/shiftdispatch/expand_sft_corpus.py"),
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

EVAL_STAGED = (
    Path("competition/evaluation/evaluate_shift_dispatch.py"),
    Path("competition/evaluation/shift_dispatch_scorer.py"),
    Path("competition/evaluation/shift_dispatch_output.schema.json"),
    Path("competition/evaluation/model_pins.json"),
    Path("competition/evaluation/system_message.txt"),
    Path("data-generation/shiftdispatch/dev_manifest.json"),
)

app = modal.App("shiftdispatch-h200-sft-round2")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _stage_files(image, staged):
    for path in staged:
        image = image.add_local_file(path, str(REMOTE / path), copy=True)
    return image


def _run(command, *, timeout=None, log_path=None, cwd=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"$ {' '.join(command)}\n{result.stdout}\n{result.stderr}", encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stdout}\n{result.stderr}"
        )
    return result.stdout


halo_image = _stage_files(
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .add_local_file(PREFETCH, str(REMOTE / PREFETCH), copy=True)
    .run_commands(f"python {REMOTE / PREFETCH} {MODEL_ID} {MODEL_REVISION} {HALO_SNAPSHOT}"),
    HALO_STAGED,
).env(
    {
        "PYTHONPATH": str(REMOTE),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
)

eval_image = _stage_files(
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.24.1", "jsonschema==4.26.0"),
    EVAL_STAGED,
).env({"PYTHONPATH": str(REMOTE)})


@app.function(image=halo_image, cpu=4.0, memory=16384, timeout=7200, volumes={"/artifacts": vol})
def expand() -> dict:
    shutil.rmtree(CORPUS_DIR, ignore_errors=True)
    _run(
        [
            sys.executable,
            str(REMOTE / "data-generation/shiftdispatch/expand_sft_corpus.py"),
            "--variants",
            str(VARIANTS),
            "--output-dir",
            str(CORPUS_DIR),
        ],
        log_path=ROUND_ROOT / "expand.log",
    )
    vol.commit()
    return {"corpus": str(CORPUS_DIR), "conversations": str(CORPUS_DIR / "conversations.jsonl")}


@app.function(image=halo_image, gpu=GPU, memory=65536, timeout=21600, volumes={"/artifacts": vol})
def train_and_merge() -> dict:
    import yaml  # noqa: PLC0415

    config = yaml.safe_load((REMOTE / SFT_CFG).read_text(encoding="utf-8"))
    config["model_name_or_path"] = str(HALO_SNAPSHOT)
    config["dataset"] = str(CORPUS_DIR / "conversations.jsonl")
    config["output_dir"] = str(CHECKPOINT_DIR)
    runtime_yaml = ROUND_ROOT / "runtime_sft.yaml"
    runtime_yaml.parent.mkdir(parents=True, exist_ok=True)
    runtime_yaml.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    _run(
        ["halo", "launch", "sft", str(runtime_yaml), "-n", "1"],
        timeout=21600,
        log_path=ROUND_ROOT / "train.log",
    )
    checkpoints = sorted(
        (entry for entry in CHECKPOINT_DIR.iterdir() if (entry / "trainer_state.json").is_file()),
        key=lambda entry: int(entry.name.rsplit("-", 1)[-1]),
    )
    if not checkpoints:
        raise RuntimeError(f"no completed checkpoint under {CHECKPOINT_DIR}")
    _run(
        [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(checkpoints[-1]),
            "--output_dir",
            str(MERGED_DIR),
            "--dtype",
            "bf16",
            "--device_map",
            "auto",
            "--no-trust_remote_code",
        ],
        timeout=7200,
        log_path=ROUND_ROOT / "merge.log",
    )
    if not MERGED_DIR.glob("*.safetensors") or not (MERGED_DIR / "config.json").is_file():
        raise RuntimeError(f"merged checkpoint incomplete under {MERGED_DIR}")
    vol.commit()
    return {"merged": str(MERGED_DIR), "adapter": str(checkpoints[-1])}


@app.function(image=eval_image, gpu=GPU, memory=65536, timeout=21600, volumes={"/artifacts": vol})
def dev_eval() -> dict:
    manifest_dst = DEV_EVAL_DIR / "manifest" / "dev_manifest.json"
    manifest_dst.parent.mkdir(parents=True, exist_ok=True)
    manifest_dst.write_bytes((REMOTE / "data-generation/shiftdispatch/dev_manifest.json").read_bytes())
    # The manifest resolves its tokenizer_path ("../../local-artifacts/...") against its own
    # parent, so with the manifest under dev_eval/manifest/ the tokenizer sits at the round root.
    tokenizer_dst = ROUND_ROOT / "local-artifacts" / "ministral-tokenizer"
    if not tokenizer_dst.is_dir():
        if not TOKENIZER_SOURCE.is_dir():
            raise FileNotFoundError(
                f"pinned tokenizer not found at {TOKENIZER_SOURCE}; it is staged by a held-out eval run"
            )
        tokenizer_dst.parent.mkdir(parents=True, exist_ok=True)
        _run(["cp", "-r", str(TOKENIZER_SOURCE), str(tokenizer_dst)])
    out_dir = DEV_EVAL_DIR / "sft_eval"
    # The evaluator requires a fresh output directory; a crashed attempt must not block a rerun.
    shutil.rmtree(out_dir, ignore_errors=True)
    _run(
        [
            sys.executable,
            "-m",
            "competition.evaluation.evaluate_shift_dispatch",
            "--model",
            str(MERGED_DIR),
            "--manifest",
            str(manifest_dst),
            "--seeds",
            *SEEDS,
            "--output-dir",
            str(out_dir),
        ],
        timeout=20000,
        log_path=DEV_EVAL_DIR / "eval.log",
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    gate = {
        "strict_successes": summary["strict_successes"],
        "completions": summary["completions"],
        "gate_passed": summary["strict_successes"] >= DEV_GATE_SUCCESSES,
        "gate": f">= {DEV_GATE_SUCCESSES}/{DEV_GATE_COMPLETIONS} dev strict successes",
    }
    (DEV_EVAL_DIR / "gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    sys.stdout.write(json.dumps({"summary": summary, "gate": gate}, indent=2, sort_keys=True) + "\n")
    return gate


@app.local_entrypoint()
def main(stage: str = "all"):
    stages = {"expand", "train", "eval"}
    selected = stages if stage == "all" else {stage}
    unknown = selected - stages
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; pick from {sorted(stages)} or all")
    if "expand" in selected:
        sys.stdout.write(f"[1/3] expanding corpus (CPU)... {expand.remote()}\n")
    if "train" in selected:
        sys.stdout.write(f"[2/3] SFT + merge (H200)... {train_and_merge.remote()}\n")
    if "eval" in selected:
        sys.stdout.write(f"[3/3] dev gate (H200)... {dev_eval.remote()}\n")
    sys.stdout.write(f"SFT_ROUND_COMPLETE output={ROUND_ROOT}\n")
