"""Owner-run, four-step Halo SFT smoke. No production dataset is accepted."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
REMOTE = Path("/opt/shift-sft")
SNAPSHOT = Path("/opt/shift-sft-model")
CFG = Path("competition/infra/sft_pass1.yaml")
EVAL = Path("competition/evaluation")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
CURRENT_DATE = "2026-12-04"
STEPS = 4
INPUTS = (
    Path("competition/infra/modal_sft_pass1.py"),
    Path("competition/infra/validate_vllm_parity.py"),
    CFG,
    EVAL / "model_pins.json",
    EVAL / "system_message.txt",
    EVAL / "shift_dispatch_output.schema.json",
    EVAL / "shift_dispatch_scorer.py",
)
LOGS = ("train.log", "merge.log")


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _bundle_hashes(root):
    return {path.as_posix(): _sha(root / path) for path in INPUTS}


def _verify_snapshot(root, snapshot):
    pins = json.loads((root / EVAL / "model_pins.json").read_text(encoding="utf-8"))
    if (
        pins["model_id"] != MODEL_ID
        or any(pins[key] != REVISION for key in ("revision", "tokenizer_revision", "chat_template_revision"))
        or pins["current_date"] != CURRENT_DATE
    ):
        raise ValueError("The smoke model or date differs from the approved pins")
    observed = {}
    for filename, key in (
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        observed[filename] = _sha(snapshot / filename)
        if observed[filename] != pins[key]:
            raise ValueError(f"Pinned snapshot hash mismatch: {filename}")
    if not any(snapshot.glob("*.safetensors")):
        raise ValueError("Pinned snapshot has no safetensor checkpoint")
    return observed


def _bake_snapshot():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=str(SNAPSHOT),
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.model"],
        token=False,
    )
    _verify_snapshot(REMOTE, SNAPSHOT)


def _diagnostic(root):
    system = (root / EVAL / "system_message.txt").read_text(encoding="utf-8")
    if f"current_date: {CURRENT_DATE}" not in system.splitlines():
        raise ValueError("The diagnostic system message lacks the canonical date line")
    schema = (root / EVAL / "shift_dispatch_output.schema.json").read_text(encoding="utf-8")
    prompt = (
        "Diagnostic-only fictional dispatch fixture. Case SMOKE-61. Confirm whether job COOLFAN-61 may be "
        "reassigned to technician LIN-61. Record CLEARANCE-61 confirms employment authorization, applicable "
        "certification, required parts, travel, and the existing appointment window. No other changes or "
        "approvals are needed. Cite CLEARANCE-61 and report a recommendation only."
    )
    action = {
        "action_id": "REASSIGN_JOB",
        "job_id": "COOLFAN-61",
        "technician_id": "LIN-61",
        "proposed_start": None,
        "evidence_ids": ["CLEARANCE-61"],
    }
    plan = {
        "decision": "PERMITTED",
        "actions": [action],
        "blockers": [],
        "required_approvals": [],
        "missing_facts": [],
    }
    case = {
        "case_id": "SMOKE-61",
        "catalogs": {
            "job_ids": ["COOLFAN-61"],
            "technician_ids": ["LIN-61"],
            "subject_ids": ["COOLFAN-61", "LIN-61"],
            "evidence_ids": ["CLEARANCE-61"],
            "approval_ids": [],
            "fact_ids": [],
        },
        "accepted_plans": [plan],
    }
    answer = {
        **plan,
        "schema_version": 1,
        "case_id": case["case_id"],
        "execution_status": "NOT_EXECUTED",
        "explanation": "The clearance covers the proposed reassignment.",
    }
    messages = [
        {"role": "system", "content": f"{system.rstrip()}\nOutput schema:\n{schema}"},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))},
    ]
    return case, messages


def _runtime_config(root, workspace):
    import yaml  # noqa: PLC0415

    from competition.infra.validate_vllm_parity import LORA_TARGET  # noqa: PLC0415

    config = yaml.safe_load((root / CFG).read_text(encoding="utf-8"))
    expected = {
        "model_name_or_path": MODEL_ID,
        "model_revision": REVISION,
        "use_peft": True,
        "lora_target_modules": LORA_TARGET.pattern,
        "max_steps": STEPS,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "packing": False,
        "test_size": 0.2,
        "eval_strategy": "no",
        "save_steps": STEPS,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "enable_efficiency_metrics": True,
        "report_to": "none",
        "push_to_hub": False,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("The checked-in config no longer fixes the approved smoke parameters")
    dataset = workspace / "diagnostic.jsonl"
    _, messages = _diagnostic(root)
    row = json.dumps({"messages": messages}, separators=(",", ":")) + "\n"
    # An identical fifth row is the loader's one held-out member. Eval remains disabled.
    dataset.write_text(row * (STEPS + 1), encoding="utf-8")
    config.update(
        model_name_or_path=str(SNAPSHOT),
        dataset=str(dataset),
        output_dir=str(workspace / "checkpoint"),
    )
    path = workspace / "train.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _loss_evidence(state):
    if state.get("global_step") != STEPS:
        raise ValueError("Trainer did not reach the prescribed final optimizer step")
    rows = [entry for entry in state.get("log_history", []) if "loss" in entry]
    if any(type(entry.get("step")) is not int for entry in rows) or [entry["step"] for entry in rows] != list(
        range(1, STEPS + 1)
    ):
        raise ValueError("Missing, duplicate, or out-of-order per-step losses")
    losses = [entry["loss"] for entry in rows]
    if any(type(loss) not in (float, int) or not math.isfinite(loss) for loss in losses):
        raise ValueError("A training loss is nonfinite")
    if losses[-1] >= losses[0]:
        raise ValueError(f"Last optimizer loss {losses[-1]} did not improve on step 1 ({losses[0]})")
    if any(type(value) is float and not math.isfinite(value) for entry in rows for value in entry.values()):
        raise ValueError("A logged gradient or profiling metric is nonfinite")
    return rows


def _checkpoint_evidence(path):
    from safetensors import safe_open  # noqa: PLC0415

    from competition.infra.validate_vllm_parity import LORA_TARGET  # noqa: PLC0415

    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != str(SNAPSHOT) or config.get("target_modules") != LORA_TARGET.pattern:
        raise ValueError("Adapter config lost the local pinned base or the language-only regex")
    weights = path / "adapter_model.safetensors"
    pattern = re.compile(r"(.+)\.lora_([AB])(?:\.default)?\.weight")
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        pairs = {}
        changed = False
        for key in tuple(tensors.keys()):
            target = pattern.fullmatch(key)
            if target is None or not LORA_TARGET.fullmatch(target[1]):
                raise ValueError(f"Unexpected saved tensor outside language LoRA: {key}")
            pairs.setdefault(target[1], set()).add(target[2])
            tensor = tensors.get_tensor(key)
            if not tensor.isfinite().all().item():
                raise ValueError(f"Nonfinite adapter weight: {key}")
            if target[2] == "B" and tensor.count_nonzero().item():
                changed = True
    if len(pairs) != 238 or any(kinds != {"A", "B"} for kinds in pairs.values()) or not changed:
        raise ValueError("Expected 238 trained language-projection adapter pairs")
    return {"sha256": _sha(weights), "projections": len(pairs), "base": config["base_model_name_or_path"]}


def _infer(root, checkpoint, *, adapter):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    from competition.evaluation.shift_dispatch_scorer import score_response  # noqa: PLC0415
    from competition.infra.validate_vllm_parity import verify_lora_modules  # noqa: PLC0415

    case, messages = _diagnostic(root)
    model = AutoModelForImageTextToText.from_pretrained(
        SNAPSHOT if adapter else checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    matched = len(verify_lora_modules([name for name, _ in model.named_modules()]))
    if adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False, local_files_only=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True, trust_remote_code=False)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.inference_mode():
        output = model.generate(**encoded, do_sample=False, max_new_tokens=320)
    text = tokenizer.decode(output[0, encoded["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
    result = {"matched_language_projections": matched, "response": text, **score_response(text, case)}
    del model
    torch.cuda.empty_cache()
    return result


def _commands(config, checkpoint, merged):
    return (
        ["halo", "launch", "sft", str(config), "-n", "1"],
        [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(checkpoint),
            "--output_dir",
            str(merged),
            "--dtype",
            "bf16",
            "--device_map",
            "auto",
            "--no-trust_remote_code",
        ],
    )


def _run_stage(command, workspace, log):
    with (workspace / log).open("x", encoding="utf-8") as stream:
        subprocess.run(command, cwd="/workspace", stdout=stream, stderr=subprocess.STDOUT, check=True)


def _run_remote(revision, bundle_hashes):
    started = monotonic()
    report = {"status": "FAIL", "source_commit": revision, "bundle_sha256": bundle_hashes, "halo_image": HALO_IMAGE}
    with tempfile.TemporaryDirectory(prefix="shift-sft-pass1-") as directory:
        workspace = Path(directory)
        try:
            report["stage"] = "preflight"
            if _bundle_hashes(REMOTE) != bundle_hashes:
                raise ValueError("Runtime input bytes differ from the verified local bundle")
            report["tokenizer_sha256"] = _verify_snapshot(REMOTE, SNAPSHOT)
            report["model_revision"] = REVISION
            report["current_date"] = CURRENT_DATE
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()
            if len(gpu) != 1 or "H200" not in gpu[0] or int(gpu[0].rsplit(",", 1)[-1]) < 80 * 1024:
                raise ValueError(f"Pass 1 needs one H200 with at least 80 GiB free: {gpu}")
            if shutil.disk_usage(workspace).free < 45 * 1024**3:
                raise ValueError("Pass 1 needs 45 GiB of free runtime scratch for checkpoint and merge")
            report["gpu_preflight"] = gpu[0]
            config = _runtime_config(REMOTE, workspace)
            report["runtime_config_sha256"] = _sha(config)
            report["diagnostic_sha256"] = _sha(workspace / "diagnostic.jsonl")
            checkpoint = workspace / "checkpoint" / f"checkpoint-{STEPS}"
            merged = workspace / "merged"
            training, merge = _commands(config, checkpoint, merged)
            report["stage"] = "train"
            _run_stage(training, workspace, "train.log")
            report["stage"] = "loss_and_adapter"
            report["optimizer_log"] = _loss_evidence(json.loads((checkpoint / "trainer_state.json").read_text()))
            report["adapter"] = _checkpoint_evidence(checkpoint)
            report["stage"] = "adapter_reload"
            report["adapter_inference"] = _infer(REMOTE, checkpoint, adapter=True)
            report["stage"] = "merge"
            _run_stage(merge, workspace, "merge.log")
            shards = sorted(merged.glob("*.safetensors"))
            if not shards:
                raise ValueError("Halo merge emitted no standalone checkpoint shards")
            report["merged_sha256"] = {path.name: _sha(path) for path in shards}
            report["stage"] = "merged_reload"
            report["merged_inference"] = _infer(REMOTE, merged, adapter=False)
            if not all(report[key]["success"] is True for key in ("adapter_inference", "merged_inference")):
                raise ValueError("Adapter and merged JSON must both pass the strict diagnostic scorer")
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            report["error"] = str(error)
        else:
            report.update(status="PASS", stage="completed")
        report["runtime_seconds"] = monotonic() - started
        files = {name: (workspace / name).read_bytes() for name in LOGS if (workspace / name).is_file()}
        files["sft_pass1_evidence.json"] = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        return files


def _verified_source(root):
    names = [path.as_posix() for path in INPUTS]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", *names], cwd=root, stdout=subprocess.DEVNULL, check=True
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *names], cwd=root, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _entrypoint(output_dir: str):
    output = Path(output_dir).expanduser().resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("The Pass 1 output directory must be outside the checkout")
    revision = _verified_source(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    files = remote_sft_pass1.remote(revision, _bundle_hashes(ROOT))
    allowed = {*LOGS, "sft_pass1_evidence.json"}
    if set(files) - allowed or "sft_pass1_evidence.json" not in files:
        raise ValueError("Unexpected artifacts from the smoke function")
    for name, data in files.items():
        (output / name).write_bytes(data)
    report = json.loads(files["sft_pass1_evidence.json"])
    sys.stdout.write(f"Pass 1 status={report['status']} evidence={output / 'sft_pass1_evidence.json'}\n")
    if report["status"] != "PASS":
        raise RuntimeError(f"Pass 1 stopped at {report['stage']}: {report.get('error', 'unknown')}")


def _make_app(modal):
    app = modal.App("shift-dispatch-sft-pass1")
    image = modal.Image.from_registry(HALO_IMAGE).entrypoint([])
    for path in INPUTS:
        image = image.add_local_file(ROOT / path, str(REMOTE / path), copy=True)
    image = image.run_function(_bake_snapshot).env(
        {
            "PYTHONPATH": f"{REMOTE}:/workspace",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "WANDB_MODE": "disabled",
            "HALO_DATA_ROOT": "/tmp/halo-sft",
        }
    )
    identity = app.function(image=image, gpu="H200", memory=49152, timeout=3600, retries=0, block_network=True)(
        _run_remote
    )
    return app, identity, app.local_entrypoint()(_entrypoint)


try:
    import modal
except ModuleNotFoundError:
    # Pure offline configuration and evidence validation do not require a Modal client.
    modal = None

if modal is not None:
    app, remote_sft_pass1, main = _make_app(modal)
