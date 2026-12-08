"""Run ShiftDispatch parity and the Base dev baseline sequentially on one H200."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from competition.infra.validate_vllm_parity import (
    MODEL_REVISION,
    validate_pre_sft_smoke,
    verify_lora_modules,
    verify_prompt_dates,
)

REMOTE = Path("/opt/shift")
_resolved = Path(__file__).resolve()
ROOT = _resolved.parents[2] if len(_resolved.parents) > 2 else REMOTE
STORE = Path("/opt/ministral-base")
VLLM_PYTHON = "/usr/bin/python3"
HF_PYTHON = "/opt/halo-hf/bin/python"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_VERSION = "0.32.0"
VLLM_IMAGE = "vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9"
GPU = "H200"
WALL_SECONDS = 7200
HOST_MEMORY_MIB = 49152
TOKEN_IDS = [0, 1, 2, 9, 32, 127, 1000, 10000]
ABS_TOLERANCE = 0.25
DATE_SCOPES = ("Pacific/Kiritimati", "Etc/GMT+12")
DEV = Path("data-generation/shiftdispatch/dev_manifest.json")
PREFETCH = Path("competition/infra/prefetch_h200_snapshot.py")
INPUT_FILES = (
    Path("competition/infra/modal_h200_gate1b.py"),
    Path("competition/infra/validate_vllm_parity.py"),
    DEV,
    *(
        Path("competition/evaluation") / name
        for name in (
            "evaluate_shift_dispatch.py",
            "shift_dispatch_scorer.py",
            "shift_dispatch_output.schema.json",
            "model_pins.json",
            "system_message.txt",
        )
    ),
)
ARTIFACTS = {
    "vllm_parity_evidence.json",
    "run.json",
    "responses.jsonl",
    "scores.jsonl",
    "summary.json",
    "dev_headroom_report.json",
    "gate1b_failure.json",
    "vllm_adapter.log",
    "vllm_merged.log",
}
ARTIFACT_VOLUME_NAME = "shiftdispatch-gate1b-artifacts"
ARTIFACT_MOUNT = Path("/artifacts")
ARTIFACT_MANIFEST = "artifact_manifest.json"
artifact_volume = None


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _tokenizer_pins(snapshot, root):
    pins = _json(root / "competition/evaluation/model_pins.json")
    if pins["revision"] != MODEL_REVISION or pins["tokenizer_revision"] != MODEL_REVISION:
        raise ValueError("model or tokenizer revision differs from the frozen model")
    for name, key in (
        ("tokenizer.json", "tokenizer_sha256"),
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        if _digest((snapshot / name).read_bytes()) != pins[key]:
            raise ValueError(f"frozen tokenizer hash differs: {name}")
    return pins


def _stage_tokenizer():
    _tokenizer_pins(STORE, REMOTE)
    # The staging link exists only inside the remote container.
    tokenizer = REMOTE / "local-artifacts/ministral-tokenizer"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.symlink_to(STORE, target_is_directory=True)


def _prompt_fixture(root):
    case = next(
        row
        for row in _json(root / DEV)["cases"]
        if row["variant_group_id"] == "DEV-MORGAN" and row["decision_class"] == "PERMITTED"
    )
    return case["prompt"], case["case"]["accepted_plans"][0]["actions"]


def _render(snapshot, root):
    from transformers import AutoTokenizer  # noqa: PLC0415

    pins = _tokenizer_pins(snapshot, root)
    assets = root / "competition/evaluation"
    system = (assets / pins["system_message_file"]).read_text(encoding="utf-8")
    if f"current_date: {pins['current_date']}" not in system.splitlines():
        raise ValueError("system prompt date line is not pinned")
    schema = (assets / "shift_dispatch_output.schema.json").read_text(encoding="utf-8")
    prompt, _ = _prompt_fixture(root)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    template = (snapshot / "chat_template.jinja").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": f"{system}\nOutput schema:\n{schema}"},
        {"role": "user", "content": prompt},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=False, add_generation_prompt=True
    )
    return {
        "host_date": date.today().isoformat(),
        "host_timezone": os.environ.get("TZ"),
        "transformers_version": version("transformers"),
        "current_date": pins["current_date"],
        "prompt_text": rendered,
        "prompt_sha256": _digest(rendered.encode()),
        "token_ids": tokenizer.encode(rendered, add_special_tokens=False),
    }


def _local_adapter(snapshot, request, adapter, merged):
    import torch  # noqa: PLC0415
    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: PLC0415
    from transformers import Mistral3ForConditionalGeneration  # noqa: PLC0415

    from competition.infra.validate_vllm_parity import LORA_TARGET  # noqa: PLC0415

    torch.manual_seed(17)
    base = (
        Mistral3ForConditionalGeneration.from_pretrained(
            snapshot, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    inventory = [name for name, _ in base.named_modules()]
    selected = verify_lora_modules(inventory)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, lora_dropout=0, target_modules=LORA_TARGET.pattern))
    lora_layers = [(name, module) for name, module in model.named_modules() if hasattr(module, "lora_B")]
    if len(lora_layers) != len(selected) or any(
        not any(name.endswith(target) for target in selected) for name, _ in lora_layers
    ):
        raise ValueError("loaded LoRA projection set differs from the verified inventory")
    with torch.no_grad():
        for _, module in lora_layers:
            module.lora_B["default"].weight.normal_(std=0.001)
    model.save_pretrained(adapter, safe_serialization=True)
    base = model.unload()
    del model
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True).eval()
    tensor = torch.tensor([request["token_ids"]], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False).logits
        local = logits[0, -1, TOKEN_IDS].float().tolist()
    model.merge_and_unload(safe_merge=True).save_pretrained(merged, safe_serialization=True)
    for asset in snapshot.iterdir():
        if (
            asset.is_file()
            and asset.suffix in {".json", ".jinja", ".model", ".tiktoken"}
            and not asset.name.startswith("model.safetensors")
        ):
            target = merged / asset.name
            if not target.exists():
                target.write_bytes(asset.read_bytes())
    return {
        "module_names": inventory,
        "local_logits": local,
        "adapter_sha256": _file_sha256(adapter / "adapter_model.safetensors"),
        "merged_weight_sha256": {path.name: _file_sha256(path) for path in sorted(merged.glob("*.safetensors"))},
    }


def _serve(model, request, adapter):
    import vllm  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"expected vLLM {VLLM_VERSION}; loaded {vllm.__version__}")
    ids = request["token_ids"]
    engine = LLM(
        model=str(model),
        tokenizer=str(STORE),
        # Both sides serve the same HF composite and the same text-only fixture.
        config_format="hf",
        load_format="safetensors",
        tokenizer_mode="hf",
        limit_mm_per_prompt={"image": 0},
        trust_remote_code=False,
        dtype="bfloat16",
        enable_lora=adapter is not None,
        max_lora_rank=8,
        logprobs_mode="raw_logits",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=len(ids) + 2048,
        gpu_memory_utilization=0.75,
    )
    model_config = engine.llm_engine.model_config
    if model_config.hf_config.architectures != ["Mistral3ForConditionalGeneration"]:
        raise ValueError("serving resolved a different architecture from the HF composite")
    if model_config.supports_multimodal_inputs:
        raise ValueError("the dispatch serving probe unexpectedly accepts image inputs")
    rendered = request["prompt_text"]
    tokenizer = engine.get_tokenizer()
    if (
        _digest(rendered.encode()) != request["prompt_sha256"]
        or tokenizer.encode(rendered, add_special_tokens=False) != ids
    ):
        raise ValueError("serving tokenizer differs from the pinned HF fixture")
    lora = LoRARequest("language-probe", 1, str(adapter)) if adapter else None
    prompt = TokensPrompt(prompt_token_ids=ids)
    sampled = engine.generate(
        [prompt],
        SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=TOKEN_IDS),
        lora_request=lora,
        use_tqdm=False,
    )[0]
    raw = sampled.outputs[0].logprobs[0]
    generated = engine.generate(
        [prompt],
        SamplingParams(temperature=0, max_tokens=2048),
        lora_request=lora,
        use_tqdm=False,
    )[0]
    answer = generated.outputs[0]
    if list(sampled.prompt_token_ids) != ids or list(generated.prompt_token_ids) != ids:
        raise ValueError("vLLM did not use the exact frozen input token IDs")
    return {
        "prompt_sha256": request["prompt_sha256"],
        "input_token_ids": list(generated.prompt_token_ids),
        "output_token_ids": list(answer.token_ids),
        "finish_reason": answer.finish_reason,
        "serving_architecture": model_config.hf_config.architectures[0],
        "transformers_version": version("transformers"),
        "tokenizer_class": type(tokenizer).__name__,
        "raw_response": answer.text,
        "logits": [raw[token].logprob for token in TOKEN_IDS],
    }


def _run_worker(python, stage, output, *args, timezone=None, log=None):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": str(REMOTE),
        "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if timezone:
        env["TZ"] = timezone
    command = [
        python,
        "-m",
        "competition.infra.modal_h200_gate1b",
        "--worker",
        stage,
        "--result",
        str(output),
        *(str(arg) for arg in args),
    ]
    if log is None:
        subprocess.run(command, cwd=REMOTE, env=env, check=True)
    else:
        with log.open("x", encoding="utf-8") as file:
            subprocess.run(command, cwd=REMOTE, env=env, check=True, stdout=file, stderr=subprocess.STDOUT)
    return _json(output)


def _parity(work):
    dates = [
        _run_worker(HF_PYTHON, "render", work / f"date-{index}.json", timezone=timezone)
        for index, timezone in enumerate(DATE_SCOPES)
    ]
    verify_prompt_dates(dates)
    request = work / "date-0.json"
    protocol = {
        "position": "last prompt token",
        "mode": "raw_logits",
        "token_ids": TOKEN_IDS,
        "absolute_tolerance": ABS_TOLERANCE,
        "prompt_sha256": dates[0]["prompt_sha256"],
        "dtype": "bfloat16",
    }
    _save(work / "logit_protocol.json", protocol)
    adapter, merged = work / "adapter", work / "merged"
    local = _run_worker(HF_PYTHON, "adapter", work / "local.json", request, adapter, merged)
    adapter_row = _run_worker(
        VLLM_PYTHON, "serve", work / "adapter.json", STORE, request, adapter, log=work.parent / "vllm_adapter.log"
    )
    merged_row = _run_worker(
        VLLM_PYTHON, "serve", work / "merged.json", merged, request, log=work.parent / "vllm_merged.log"
    )
    return {
        "parity_mode": "pre_sft",
        "temperature": 0,
        "current_date": dates[0]["current_date"],
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION,
        "engine_revision": VLLM_VERSION,
        "dtype": "bfloat16",
        "logit_protocol": protocol,
        "logit_protocol_sha256": _digest(json.dumps(protocol, sort_keys=True).encode()),
        "logit_absolute_tolerance": ABS_TOLERANCE,
        "host_date_renders": dates,
        "module_names": local["module_names"],
        "adapter_sha256": local["adapter_sha256"],
        "merged_weight_sha256": local["merged_weight_sha256"],
        "rows": [
            {
                "logit_token_ids": TOKEN_IDS,
                "local_logits": local["local_logits"],
                "expected_actions": _prompt_fixture(REMOTE)[1],
                "adapter": adapter_row,
                "merged": merged_row,
            }
        ],
    }


def _summarize_dev(manifest, scored, summary, profile):
    rows = manifest["cases"]
    by_id = {row["case"]["case_id"]: row for row in rows}
    keys = {(case_id, seed) for case_id in by_id for seed in (17, 43, 101)}
    if len(rows) != 60 or len(keys) != 180 or len(scored) != 180:
        raise ValueError("dev report requires 60 cases and exactly 180 scored completions")
    families = {}
    failures = Counter(dict.fromkeys(("JSON", "SCHEMA", "SEMANTIC", "TRUNCATED", "MODEL_TIMEOUT"), 0))
    for row in scored:
        key = row["case_id"], row["seed"]
        if key not in keys or type(row["success"]) is not bool:
            raise ValueError(f"missing, duplicate, or unscored dev completion: {key}")
        keys.remove(key)
        if not row["success"]:
            failures[row["stage"]] += 1
        for family in by_id[row["case_id"]]["constraint_families"]:
            result = families.setdefault(family, {"successes": 0, "completions": 0})
            result["completions"] += 1
            result["successes"] += int(row["success"])
    if sum(row["success"] for row in scored) != summary["strict_successes"]:
        raise ValueError("dev summary does not match the ledger")
    for values in families.values():
        values["strict_success_rate"] = values["successes"] / values["completions"]
    return {
        **summary,
        "per_constraint_family": families,
        "failure_stages": dict(failures),
        "profile": profile,
        "minimum_observed_gain_pp_at_neff_240": 23.3333333333,
        "dev_base_ceiling_signal": summary["strict_successes"] > 138,
    }


def _dev(output):
    import torch  # noqa: PLC0415

    from competition.evaluation.evaluate_shift_dispatch import main as evaluate  # noqa: PLC0415

    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    evaluate(
        [
            "--model",
            str(STORE),
            "--manifest",
            str(REMOTE / DEV),
            "--seeds",
            "17",
            "43",
            "101",
            "--output-dir",
            str(output),
        ]
    )
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    profile = {
        "device": props.name,
        "wall_seconds": monotonic() - start,
        "torch_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    with (output / "scores.jsonl").open(encoding="utf-8") as source:
        scored = [json.loads(line) for line in source]
    return _summarize_dev(_json(REMOTE / DEV), scored, _json(output / "summary.json"), profile)


def _new_run_id(revision: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{revision[:8]}-{uuid.uuid4().hex[:8]}"


def _validate_run_id(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise ValueError(f"invalid run_id: {run_id!r}")
    return run_id


def _read_volume_bytes(relpath: str) -> bytes:
    if artifact_volume is None:
        raise RuntimeError("artifact volume is not initialized")
    return b"".join(artifact_volume.read_file(relpath))


def _gpu(revision: str, run_id: str | None = None):
    import tempfile  # noqa: PLC0415

    if artifact_volume is None:
        raise RuntimeError("artifact volume is not initialized")
    run_id = _validate_run_id(run_id or _new_run_id(revision))
    actual = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(actual) != 1 or GPU not in actual[0]:
        raise RuntimeError(f"expected a single H200; found {actual!r}")
    _tokenizer_pins(STORE, REMOTE)
    with tempfile.TemporaryDirectory(prefix="shiftdispatch-h200-") as tmp:
        root = Path(tmp)
        work, results = root / "work", root / "dev"
        work.mkdir()
        stage = "B"
        try:
            parity = _parity(work)
            parity["launcher_revision"] = revision
            _save(root / "vllm_parity_evidence.json", parity)
            validate_pre_sft_smoke(parity)
            stage = "C"
            _run_worker(HF_PYTHON, "dev", root / "dev_headroom_report.json", results)
        except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
            _save(root / "gate1b_failure.json", {"stage": stage, "error": str(error)})
        run_dir = ARTIFACT_MOUNT / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        files = {}
        for directory in (results, root):
            if directory.exists():
                for path in sorted(directory.iterdir()):
                    if path.name in ARTIFACTS and path.is_file():
                        target = run_dir / path.name
                        shutil.copy2(path, target)
                        files[path.name] = {
                            "size": target.stat().st_size,
                            "sha256": _file_sha256(target),
                        }
        manifest = {
            "run_id": run_id,
            "revision": revision,
            "files": files,
        }
        _save(run_dir / ARTIFACT_MANIFEST, manifest)
        artifact_volume.commit()
        return {
            "run_id": run_id,
            "revision": revision,
            "manifest_relpath": f"runs/{run_id}/{ARTIFACT_MANIFEST}",
        }


def _entrypoint(output_dir: str):
    dest = Path(output_dir).expanduser().resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("output directory must be outside the checkout")
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", PREFETCH, *INPUT_FILES], cwd=ROOT, check=True, stdout=subprocess.DEVNULL
    )
    if (
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", PREFETCH, *INPUT_FILES], cwd=ROOT, check=False
        ).returncode
        != 0
    ):
        raise ValueError("commit changes to the H200 launch inputs before launching")
    if dest.exists():
        raise FileExistsError(f"output directory already exists: {dest}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    recover = os.environ.get("SHIFTDISPATCH_RECOVER_RUN_ID", "").strip()
    if recover:
        run_id = _validate_run_id(recover)
        receipt = {"run_id": run_id, "manifest_relpath": f"runs/{run_id}/{ARTIFACT_MANIFEST}"}
    else:
        run_id = _new_run_id(revision)
        sys.stdout.write(f"H200_RUN_ID: {run_id}\n")
        sys.stdout.flush()
        receipt = run_h200.remote(revision, run_id)
    manifest = json.loads(_read_volume_bytes(receipt["manifest_relpath"]))
    if manifest.get("run_id") != receipt["run_id"]:
        raise ValueError("artifact manifest run_id does not match receipt")
    files = manifest.get("files")
    if not isinstance(files, dict) or not set(files) <= ARTIFACTS:
        raise ValueError("unexpected remote result filename")
    outputs = {}
    for name, meta in files.items():
        content = _read_volume_bytes(f"runs/{receipt['run_id']}/{name}")
        if len(content) != meta["size"] or _digest(content) != meta["sha256"]:
            raise ValueError(f"artifact checksum mismatch for {name}")
        outputs[name] = content
    dest.mkdir(parents=True, exist_ok=False)
    for name, content in outputs.items():
        (dest / name).write_bytes(content)
    if "gate1b_failure.json" in outputs:
        raise RuntimeError(f"H200 gate stopped; see {dest / 'gate1b_failure.json'}")
    if outputs.keys() != ARTIFACTS - {"gate1b_failure.json"}:
        raise RuntimeError("incomplete H200 evidence")
    validate_pre_sft_smoke(_json(dest / "vllm_parity_evidence.json"))
    sys.stdout.write(f"RUNS_B_AND_C_COMPLETE: {dest}\n")


def _define_app(sdk):
    global artifact_volume
    application = sdk.App("shiftdispatch-h200-gate1b")
    artifact_volume = sdk.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True)
    container = (
        sdk.Image.from_registry(VLLM_IMAGE, add_python="3.12")
        .entrypoint([])
        .run_commands(
            f"PY={VLLM_PYTHON} && "
            '(command -v uv >/dev/null 2>&1 && uv venv --seed --python "$PY" /opt/halo-hf '
            '|| "$PY" -m venv /opt/halo-hf '
            "|| (apt-get update && apt-get install -y --no-install-recommends python3-venv "
            '&& "$PY" -m venv /opt/halo-hf)) '
            "&& /opt/halo-hf/bin/python -m pip --version "
            '&& "$PY" -c "import vllm, huggingface_hub"',
            f"{HF_PYTHON} -m pip install --index-url https://download.pytorch.org/whl/cu130 "
            "torch==2.11.0+cu130 torchvision==0.26.0+cu130",
            f"{HF_PYTHON} -m pip install transformers==5.24.1 peft==0.22.0 jsonschema==4.26.0 huggingface-hub==1.33.0",
        )
    )
    container = (
        container.add_local_file(ROOT / PREFETCH, str(REMOTE / PREFETCH), copy=True)
        .run_commands(f"{VLLM_PYTHON} {REMOTE / PREFETCH} {MODEL_ID} {MODEL_REVISION} {STORE}")
        .env({"PYTHONPATH": str(REMOTE)})
    )
    for path in INPUT_FILES:
        container = container.add_local_file(ROOT / path, str(REMOTE / path), copy=True)
    container = container.run_commands(
        f"PYTHONPATH={REMOTE} {VLLM_PYTHON} -m competition.infra.modal_h200_gate1b --worker stage-tokenizer"
    )
    remote = application.function(
        image=container,
        gpu=GPU,
        memory=HOST_MEMORY_MIB,
        timeout=WALL_SECONDS,
        volumes={str(ARTIFACT_MOUNT): artifact_volume},
        block_network=True,
        retries=0,
    )(_gpu)
    entrypoint = application.local_entrypoint()(_entrypoint)
    return application, remote, entrypoint


def _worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("stage-tokenizer", "render", "adapter", "serve", "dev"), required=True)
    parser.add_argument("--result", type=Path, required=False)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.worker == "stage-tokenizer":
        _stage_tokenizer()
        return
    if args.result is None:
        parser.error("--result is required for this worker stage")
    if args.worker == "render":
        output = _render(STORE, REMOTE)
    elif args.worker == "adapter":
        request, adapter, merged = args.paths
        output = _local_adapter(STORE, _json(request), adapter, merged)
    elif args.worker == "serve":
        model, request, *adapter = args.paths
        output = _serve(model, _json(request), adapter[0] if adapter else None)
    else:
        output = _dev(args.paths[0])
    _save(args.result, output)


try:
    import modal
except ModuleNotFoundError:
    modal = None

if modal is not None and __name__ != "__main__":
    app, run_h200, main = _define_app(modal)

if __name__ == "__main__":
    _worker()
