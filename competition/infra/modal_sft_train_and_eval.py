"""Run ShiftDispatch Halo SFT LoRA, merge, strict vLLM serving parity, and dev evaluation on H200."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from competition.infra.validate_vllm_parity import (
    LORA_TARGET,
    MODEL_REVISION,
    validate,
    verify_lora_modules,
    verify_prompt_dates,
)

REMOTE = Path("/opt/shift")
_resolved = Path(__file__).resolve()
ROOT = _resolved.parents[2] if len(_resolved.parents) > 2 else REMOTE
HALO_SNAPSHOT = Path("/opt/shift-sft-model")
VLLM_STORE = Path("/opt/ministral-base")
VLLM_PYTHON = "/usr/bin/python3"
HF_PYTHON = "/opt/halo-hf/bin/python"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
VLLM_IMAGE = "vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
CURRENT_DATE = "2026-12-04"
VLLM_VERSION = "0.32.0"
GPU = "H200"
HOST_MEMORY_MIB = 65536
TRAIN_WALL_SECONDS = 5400
EVAL_WALL_SECONDS = 7200
MAX_LORA_RANK = 32
TOKEN_IDS = [0, 1, 2, 9, 32, 127, 1000, 10000]
ABS_TOLERANCE = 0.25
DATE_SCOPES = ("Pacific/Kiritimati", "Etc/GMT+12")

CFG = Path("competition/infra/sft_shiftdispatch.yaml")
PREFETCH = Path("competition/infra/prefetch_h200_snapshot.py")
DEV = Path("data-generation/shiftdispatch/dev_manifest.json")
EVAL_DIR = Path("competition/evaluation")
SOURCES_DIR = Path("competition/sources")
INPUT_FILES = (
    Path("competition/infra/modal_sft_train_and_eval.py"),
    Path("competition/infra/validate_vllm_parity.py"),
    CFG,
    DEV,
    Path("data-generation/shiftdispatch/build_sft_fixtures.py"),
    Path("data-generation/shiftdispatch/check_leakage.py"),
    SOURCES_DIR / "manifest.json",
    SOURCES_DIR / "federal/epa_section_608_certification.txt",
    SOURCES_DIR / "federal/epa_section_608_types.txt",
    SOURCES_DIR / "employer/fictional_refrigeration_authorization.txt",
    SOURCES_DIR / "employer/fictional_dispatch_window.txt",
    SOURCES_DIR / "employer/fictional_parts_policy.txt",
    *(
        EVAL_DIR / name
        for name in (
            "evaluate_shift_dispatch.py",
            "shift_dispatch_scorer.py",
            "shift_dispatch_output.schema.json",
            "model_pins.json",
            "system_message.txt",
        )
    ),
)

ARTIFACT_VOLUME_NAME = "shiftdispatch-sft-artifacts"
ARTIFACT_MOUNT = Path("/artifacts")
ARTIFACT_MANIFEST = "artifact_manifest.json"
CHECKPOINT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")
DOWNLOAD_ROOT_FILES = {
    "sft_train_report.json",
    "runtime_sft.yaml",
    "train.log",
    "merge.log",
    "vllm_parity_evidence.json",
    "vllm_adapter.log",
    "vllm_merged.log",
    "run.json",
    "responses.jsonl",
    "scores.jsonl",
    "summary.json",
    "dev_eval_report.json",
    "sft_pipeline_failure.json",
}
DOWNLOAD_SUBDIRS = ("dataset", "hf_adapter")
artifact_volume = None


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _bundle_hashes(root):
    return {path.as_posix(): _file_sha256(root / path) for path in (PREFETCH, *INPUT_FILES)}


def _verify_snapshot(root, snapshot):
    pins = _json(root / EVAL_DIR / "model_pins.json")
    if (
        pins["model_id"] != MODEL_ID
        or any(pins[key] != MODEL_REVISION for key in ("revision", "tokenizer_revision", "chat_template_revision"))
        or pins["current_date"] != CURRENT_DATE
    ):
        raise ValueError("pinned model or current_date differs from approved model_pins.json")
    observed = {}
    for filename, key in (
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        observed[filename] = _file_sha256(snapshot / filename)
        if observed[filename] != pins[key]:
            raise ValueError(f"pinned snapshot hash mismatch: {filename}")
    if not any(snapshot.glob("*.safetensors")):
        raise ValueError(f"snapshot at {snapshot} has no safetensors weights")
    return observed


def _stage_vllm_tokenizer():
    _verify_snapshot(REMOTE, VLLM_STORE)
    tokenizer = REMOTE / "local-artifacts/ministral-tokenizer"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    if not tokenizer.exists():
        tokenizer.symlink_to(VLLM_STORE, target_is_directory=True)


def _new_run_id(revision: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{revision[:8]}-{uuid.uuid4().hex[:8]}"


def _validate_run_id(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise ValueError(f"invalid run_id: {run_id!r}")
    return run_id


def _load_dataset_builder(root):
    import importlib.util  # noqa: PLC0415

    builder_path = root / "data-generation/shiftdispatch/build_sft_fixtures.py"
    spec = importlib.util.spec_from_file_location("shiftdispatch_build_sft_fixtures", builder_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load ShiftDispatch dataset builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prepare_runtime_sft_config(root, snapshot, conversations_path, checkpoints_dir, output_yaml):
    import yaml  # noqa: PLC0415

    config = yaml.safe_load((root / CFG).read_text(encoding="utf-8"))
    required = {
        "model_name_or_path": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "conversation_field": "prompt",
        "assistant_message_template": "[/INST]",
        "use_peft": True,
        "lora_target_modules": LORA_TARGET.pattern,
        "packing": False,
        "eval_strategy": "no",
        "report_to": "none",
        "push_to_hub": False,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"checked-in SFT config {key}={config.get(key)!r} differs from {expected!r}")
    if type(config.get("lora_r")) is not int or not (1 <= config["lora_r"] <= MAX_LORA_RANK):
        raise ValueError(f"lora_r must be an integer in [1, {MAX_LORA_RANK}]")
    if type(config.get("max_length")) is not int or config["max_length"] < 3072:
        raise ValueError("max_length must be >= 3072 so no ShiftDispatch conversation is dropped")
    first_row = json.loads(conversations_path.read_text(encoding="utf-8").splitlines()[0])
    if config["conversation_field"] not in first_row:
        raise ValueError("dataset conversation column does not match SFT conversation_field")
    config.update(
        model_name_or_path=str(snapshot),
        dataset=str(conversations_path),
        output_dir=str(checkpoints_dir),
    )
    output_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config


def _resolve_final_checkpoint(checkpoints_dir):
    candidates = []
    if checkpoints_dir.is_dir():
        for entry in checkpoints_dir.iterdir():
            match = CHECKPOINT_STEP_RE.fullmatch(entry.name)
            if match and (entry / "trainer_state.json").is_file():
                candidates.append((int(match[1]), entry))
    if not candidates:
        raise ValueError(f"no completed checkpoint-<step> directory found under {checkpoints_dir}")
    step, final_dir = max(candidates, key=lambda pair: pair[0])
    state = _json(final_dir / "trainer_state.json")
    if state.get("global_step") != step or state.get("max_steps") != step:
        raise ValueError(f"checkpoint-{step} trainer_state global_step/max_steps mismatch")
    return final_dir, state


def _verify_training_loss(state):
    rows = [entry for entry in state.get("log_history", []) if "loss" in entry]
    if len(rows) < 2:
        raise ValueError("expected at least two logged loss entries across SFT training")
    steps = [entry.get("step") for entry in rows]
    if any(type(step) is not int for step in steps) or steps != sorted(set(steps)):
        raise ValueError("logged optimizer steps are missing, duplicated, or out of order")
    losses = [entry["loss"] for entry in rows]
    if any(type(loss) not in (int, float) or not math.isfinite(loss) for loss in losses):
        raise ValueError("a logged SFT loss is nonfinite")
    if losses[-1] >= losses[0]:
        raise ValueError(f"final logged SFT loss {losses[-1]} did not improve over initial loss {losses[0]}")
    if any(type(val) is float and not math.isfinite(val) for entry in rows for val in entry.values()):
        raise ValueError("a logged gradient or efficiency metric is nonfinite")
    return rows


def _verify_saved_adapter(adapter_dir, expected_base):
    from safetensors import safe_open  # noqa: PLC0415

    config = _json(adapter_dir / "adapter_config.json")
    if (
        config.get("base_model_name_or_path") != str(expected_base)
        or config.get("target_modules") != LORA_TARGET.pattern
    ):
        raise ValueError("saved adapter_config.json lost the pinned base path or language-only LoRA regex")
    weights = adapter_dir / "adapter_model.safetensors"
    pattern = re.compile(r"(.+)\.lora_([AB])(?:\.default)?\.weight")
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        pairs = {}
        changed = False
        for key in tuple(tensors.keys()):
            match = pattern.fullmatch(key)
            if match is None or not LORA_TARGET.fullmatch(match[1]):
                raise ValueError(f"unexpected adapter tensor outside language LoRA: {key}")
            pairs.setdefault(match[1], set()).add(match[2])
            tensor = tensors.get_tensor(key)
            if not tensor.isfinite().all().item():
                raise ValueError(f"nonfinite adapter tensor: {key}")
            if match[2] == "B" and tensor.count_nonzero().item():
                changed = True
    if len(pairs) != 238 or any(kinds != {"A", "B"} for kinds in pairs.values()) or not changed:
        raise ValueError("expected 238 trained finite language-projection LoRA A/B pairs")
    return {"sha256": _file_sha256(weights), "projections": len(pairs), "lora_r": config.get("r")}


def _export_hf_ready_adapter(adapter_dir, hf_adapter_dir):
    shutil.copytree(adapter_dir, hf_adapter_dir)
    for transient in (
        "trainer_state.json",
        "training_args.bin",
        "optimizer.pt",
        "optimizer.bin",
        "scheduler.pt",
    ):
        target = hf_adapter_dir / transient
        if target.exists():
            target.unlink()
    for rng in hf_adapter_dir.glob("rng_state*.pth"):
        rng.unlink()
    config_path = hf_adapter_dir / "adapter_config.json"
    config = _json(config_path)
    config["base_model_name_or_path"] = MODEL_ID
    config["revision"] = MODEL_REVISION
    _save(config_path, config)


def _commands(config_yaml, adapter_dir, merged_dir):
    return (
        ["halo", "launch", "sft", str(config_yaml), "-n", "1"],
        [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(adapter_dir),
            "--output_dir",
            str(merged_dir),
            "--dtype",
            "bf16",
            "--device_map",
            "auto",
            "--no-trust_remote_code",
        ],
    )


def _record_manifest_files(run_dir):
    files = {}
    for name in sorted(DOWNLOAD_ROOT_FILES):
        candidate = run_dir / name
        if candidate.is_file():
            files[name] = {"size": candidate.stat().st_size, "sha256": _file_sha256(candidate)}
    for subdir in DOWNLOAD_SUBDIRS:
        folder = run_dir / subdir
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(run_dir).as_posix()
                    files[rel] = {"size": path.stat().st_size, "sha256": _file_sha256(path)}
    return files


def _run_sft_stage(revision: str, run_id: str, bundle_hashes: dict[str, str]):
    if artifact_volume is None:
        raise RuntimeError("artifact volume is not initialized")
    run_id = _validate_run_id(run_id)
    started = monotonic()
    run_dir = ARTIFACT_MOUNT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "FAIL",
        "stage": "preflight",
        "run_id": run_id,
        "source_commit": revision,
        "halo_image": HALO_IMAGE,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "current_date": CURRENT_DATE,
    }
    with tempfile.TemporaryDirectory(prefix="shiftdispatch-sft-train-") as tmp:
        workspace = Path(tmp)
        try:
            if _bundle_hashes(REMOTE) != bundle_hashes:
                raise ValueError("remote runtime bundle SHA-256 differs from verified local checkout")
            report["tokenizer_sha256"] = _verify_snapshot(REMOTE, HALO_SNAPSHOT)
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()
            if len(gpu) != 1 or GPU not in gpu[0] or int(gpu[0].rsplit(",", 1)[-1]) < 80 * 1024:
                raise ValueError(f"SFT training requires one H200 with >= 80 GiB free VRAM: {gpu!r}")
            if shutil.disk_usage(workspace).free < 50 * 1024**3:
                raise ValueError("SFT training requires >= 50 GiB free runtime scratch disk")
            report["gpu_preflight"] = gpu[0]

            report["stage"] = "build_corpus"
            builder = _load_dataset_builder(REMOTE)
            dataset_dir = run_dir / "dataset"
            corpus_report = builder.export_verified_dataset(dataset_dir, corpus=True, root=REMOTE)
            report["corpus"] = {
                "rows": corpus_report["rows"],
                "scorer_passes": corpus_report["scorer_passes"],
                "unresolved_dev_leakage_flags": corpus_report["unresolved_dev_leakage_flags"],
                "output_sha256": corpus_report["output_sha256"],
            }

            report["stage"] = "prepare_config"
            checkpoints_dir = workspace / "checkpoints"
            runtime_yaml = run_dir / "runtime_sft.yaml"
            _prepare_runtime_sft_config(
                REMOTE, HALO_SNAPSHOT, dataset_dir / "conversations.jsonl", checkpoints_dir, runtime_yaml
            )
            report["runtime_config_sha256"] = _file_sha256(runtime_yaml)

            report["stage"] = "train"
            train_cmd, _ = _commands(runtime_yaml, checkpoints_dir, workspace / "unused")
            with (run_dir / "train.log").open("x", encoding="utf-8") as log_stream:
                subprocess.run(train_cmd, cwd="/workspace", stdout=log_stream, stderr=subprocess.STDOUT, check=True)

            report["stage"] = "verify_adapter"
            final_ckpt, state = _resolve_final_checkpoint(checkpoints_dir)
            losses = _verify_training_loss(state)
            adapter_info = _verify_saved_adapter(final_ckpt, HALO_SNAPSHOT)
            shutil.copytree(final_ckpt, run_dir / "adapter")
            _export_hf_ready_adapter(final_ckpt, run_dir / "hf_adapter")
            report["global_step"] = state["global_step"]
            report["initial_loss"] = losses[0]["loss"]
            report["final_loss"] = losses[-1]["loss"]
            report["log_history"] = losses
            report["adapter"] = adapter_info
            report["hf_adapter_sha256"] = _file_sha256(run_dir / "hf_adapter/adapter_model.safetensors")

            report["stage"] = "merge"
            merged_dir = run_dir / "merged"
            _, merge_cmd = _commands(runtime_yaml, run_dir / "adapter", merged_dir)
            with (run_dir / "merge.log").open("x", encoding="utf-8") as log_stream:
                subprocess.run(merge_cmd, cwd="/workspace", stdout=log_stream, stderr=subprocess.STDOUT, check=True)
            shards = sorted(merged_dir.glob("*.safetensors"))
            if (
                not shards
                or not (merged_dir / "config.json").is_file()
                or (merged_dir / "adapter_config.json").exists()
            ):
                raise ValueError("merged checkpoint is incomplete or retained a root adapter_config.json")
            if _json(merged_dir / "config.json").get("model_type") != "mistral3":
                raise ValueError("merged checkpoint config.json lost model_type='mistral3'")
            report["merged_weight_sha256"] = {path.name: _file_sha256(path) for path in shards}
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            report["error"] = str(error)
            _save(
                run_dir / "sft_pipeline_failure.json",
                {"phase": "train_and_merge", "stage": report["stage"], "error": str(error)},
            )
        else:
            report.update(status="PASS", stage="completed")
        report["runtime_seconds"] = monotonic() - started
        _save(run_dir / "sft_train_report.json", report)
        _save(
            run_dir / ARTIFACT_MANIFEST,
            {"run_id": run_id, "revision": revision, "phase": "train_only", "files": _record_manifest_files(run_dir)},
        )
        artifact_volume.commit()
        return {"run_id": run_id, "status": report["status"], "stage": report["stage"], "error": report.get("error")}


def _prompt_fixture(root):
    case = next(
        row
        for row in _json(root / DEV)["cases"]
        if row["variant_group_id"] == "DEV-MORGAN" and row["decision_class"] == "PERMITTED"
    )
    return case["prompt"], case["case"]["accepted_plans"][0]["actions"]


def _render_fixture(snapshot, root):
    from transformers import AutoTokenizer  # noqa: PLC0415

    _verify_snapshot(root, snapshot)
    pins = _json(root / EVAL_DIR / "model_pins.json")
    system = (root / EVAL_DIR / pins["system_message_file"]).read_text(encoding="utf-8")
    if f"current_date: {pins['current_date']}" not in system.splitlines():
        raise ValueError("system prompt date line is not pinned")
    schema = (root / EVAL_DIR / "shift_dispatch_output.schema.json").read_text(encoding="utf-8")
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
        "prompt_sha256": _digest(rendered.encode("utf-8")),
        "token_ids": tokenizer.encode(rendered, add_special_tokens=False),
    }


def _local_trained_logits(snapshot, request, adapter_dir):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import Mistral3ForConditionalGeneration  # noqa: PLC0415

    base = (
        Mistral3ForConditionalGeneration.from_pretrained(
            snapshot, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    inventory = [name for name, _ in base.named_modules()]
    verify_lora_modules(inventory)
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False, local_files_only=True).eval()
    tensor = torch.tensor([request["token_ids"]], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False).logits
        local = logits[0, -1, TOKEN_IDS].float().tolist()
    return {
        "module_names": inventory,
        "local_logits": local,
        "adapter_sha256": _file_sha256(adapter_dir / "adapter_model.safetensors"),
    }


def _serve_vllm(model_path, request, adapter_dir=None):
    import vllm  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"expected vLLM {VLLM_VERSION}; loaded {vllm.__version__}")
    ids = request["token_ids"]
    engine = LLM(
        model=str(model_path),
        tokenizer=str(VLLM_STORE),
        config_format="hf",
        load_format="safetensors",
        tokenizer_mode="hf",
        limit_mm_per_prompt={"image": 0},
        trust_remote_code=False,
        dtype="bfloat16",
        enable_lora=adapter_dir is not None,
        max_lora_rank=MAX_LORA_RANK,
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
        raise ValueError("dispatch serving unexpectedly accepts image inputs")
    rendered = request["prompt_text"]
    tokenizer = engine.get_tokenizer()
    if (
        _digest(rendered.encode("utf-8")) != request["prompt_sha256"]
        or tokenizer.encode(rendered, add_special_tokens=False) != ids
    ):
        raise ValueError("serving tokenizer differs from the pinned HF fixture")
    lora = LoRARequest("shiftdispatch-sft", 1, str(adapter_dir)) if adapter_dir else None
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


def _summarize_eval(manifest, scored, summary, profile):
    rows = manifest["cases"]
    by_id = {row["case"]["case_id"]: row for row in rows}
    keys = {(case_id, seed) for case_id in by_id for seed in (17, 43, 101)}
    if len(scored) != len(keys):
        raise ValueError(f"expected {len(keys)} scored completions; got {len(scored)}")
    families = {}
    failures = Counter(dict.fromkeys(("JSON", "SCHEMA", "SEMANTIC", "TRUNCATED", "MODEL_TIMEOUT"), 0))
    for row in scored:
        key = row["case_id"], row["seed"]
        if key not in keys or type(row["success"]) is not bool:
            raise ValueError(f"missing, duplicate, or unscored completion: {key}")
        keys.remove(key)
        if not row["success"]:
            failures[row["stage"]] += 1
        for family in by_id[row["case_id"]].get("constraint_families", ()):
            bucket = families.setdefault(family, {"successes": 0, "completions": 0})
            bucket["completions"] += 1
            bucket["successes"] += int(row["success"])
    if sum(row["success"] for row in scored) != summary["strict_successes"]:
        raise ValueError("evaluation summary does not match scores.jsonl")
    for values in families.values():
        values["strict_success_rate"] = values["successes"] / values["completions"]
    return {
        **summary,
        "per_constraint_family": families,
        "failure_stages": dict(failures),
        "profile": profile,
    }


def _evaluate_merged(merged_dir, manifest_path, output_dir):
    import torch  # noqa: PLC0415

    from competition.evaluation.evaluate_shift_dispatch import main as evaluate  # noqa: PLC0415

    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    evaluate(
        [
            "--model",
            str(merged_dir),
            "--manifest",
            str(manifest_path),
            "--seeds",
            "17",
            "43",
            "101",
            "--output-dir",
            str(output_dir),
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
    with (output_dir / "scores.jsonl").open(encoding="utf-8") as source:
        scored = [json.loads(line) for line in source]
    return _summarize_eval(_json(manifest_path), scored, _json(output_dir / "summary.json"), profile)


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
        "competition.infra.modal_sft_train_and_eval",
        "--worker",
        stage,
        "--result",
        str(output),
        *(str(arg) for arg in args),
    ]
    if log is None:
        subprocess.run(command, cwd=REMOTE, env=env, check=True)
    else:
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run(command, cwd=REMOTE, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return _json(output)


def _strict_parity(work, adapter_dir, merged_dir, run_dir):
    local_adapter = work / "adapter_for_vllm"
    shutil.copytree(adapter_dir, local_adapter)
    cfg = _json(local_adapter / "adapter_config.json")
    cfg["base_model_name_or_path"] = str(VLLM_STORE)
    _save(local_adapter / "adapter_config.json", cfg)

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
    local = _run_worker(HF_PYTHON, "local-logits", work / "local.json", request, local_adapter)
    adapter_row = _run_worker(
        VLLM_PYTHON,
        "serve",
        work / "adapter.json",
        VLLM_STORE,
        request,
        local_adapter,
        log=run_dir / "vllm_adapter.log",
    )
    merged_row = _run_worker(
        VLLM_PYTHON,
        "serve",
        work / "merged.json",
        merged_dir,
        request,
        log=run_dir / "vllm_merged.log",
    )
    merged_hashes = {path.name: _file_sha256(path) for path in sorted(merged_dir.glob("*.safetensors"))}
    return {
        "parity_mode": "strict",
        "temperature": 0,
        "current_date": dates[0]["current_date"],
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION,
        "engine_revision": VLLM_VERSION,
        "dtype": "bfloat16",
        "logit_protocol": protocol,
        "logit_protocol_sha256": _digest(json.dumps(protocol, sort_keys=True).encode("utf-8")),
        "logit_absolute_tolerance": ABS_TOLERANCE,
        "host_date_renders": dates,
        "module_names": local["module_names"],
        "adapter_sha256": local["adapter_sha256"],
        "merged_weight_sha256": merged_hashes,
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


def _run_parity_and_eval_stage(revision: str, run_id: str, bundle_hashes: dict[str, str]):
    if artifact_volume is None:
        raise RuntimeError("artifact volume is not initialized")
    run_id = _validate_run_id(run_id)
    artifact_volume.reload()
    run_dir = ARTIFACT_MOUNT / "runs" / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"volume run directory does not exist: {run_dir}")
    actual = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(actual) != 1 or GPU not in actual[0]:
        raise RuntimeError(f"expected a single H200; found {actual!r}")

    stage = "preflight"
    with tempfile.TemporaryDirectory(prefix="shiftdispatch-post-sft-") as tmp:
        root = Path(tmp)
        work, eval_out = root / "work", root / "eval"
        work.mkdir()
        try:
            if _bundle_hashes(REMOTE) != bundle_hashes:
                raise ValueError("remote evaluation bundle SHA-256 differs from verified local checkout")
            _verify_snapshot(REMOTE, VLLM_STORE)
            train_report = _json(run_dir / "sft_train_report.json")
            if train_report.get("status") != "PASS":
                raise ValueError(f"cannot evaluate failed SFT run: {train_report.get('error')}")
            adapter_dir, merged_dir = run_dir / "adapter", run_dir / "merged"
            if _file_sha256(adapter_dir / "adapter_model.safetensors") != train_report["adapter"]["sha256"]:
                raise ValueError("volume adapter_model.safetensors checksum differs from SFT report")
            for shard_name, expected_sha in train_report["merged_weight_sha256"].items():
                if _file_sha256(merged_dir / shard_name) != expected_sha:
                    raise ValueError(f"volume merged shard checksum differs: {shard_name}")

            stage = "strict_vllm_parity"
            parity = _strict_parity(work, adapter_dir, merged_dir, run_dir)
            parity["launcher_revision"] = revision
            parity["sft_run_id"] = run_id
            _save(run_dir / "vllm_parity_evidence.json", parity)
            validate(parity)

            stage = "dev_evaluation"
            report = _run_worker(HF_PYTHON, "eval", root / "dev_eval_report.json", merged_dir, REMOTE / DEV, eval_out)
            shutil.copy2(root / "dev_eval_report.json", run_dir / "dev_eval_report.json")
            for name in ("run.json", "responses.jsonl", "scores.jsonl", "summary.json"):
                shutil.copy2(eval_out / name, run_dir / name)
            _ = report
        except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
            _save(
                run_dir / "sft_pipeline_failure.json",
                {"phase": "parity_and_eval", "stage": stage, "error": str(error)},
            )

    manifest = {
        "run_id": run_id,
        "revision": revision,
        "phase": "complete",
        "files": _record_manifest_files(run_dir),
    }
    _save(run_dir / ARTIFACT_MANIFEST, manifest)
    artifact_volume.commit()
    return {
        "run_id": run_id,
        "revision": revision,
        "manifest_relpath": f"runs/{run_id}/{ARTIFACT_MANIFEST}",
    }


def _read_volume_bytes(relpath: str) -> bytes:
    if artifact_volume is None:
        raise RuntimeError("artifact volume is not initialized")
    return b"".join(artifact_volume.read_file(relpath))


def _verified_source(root):
    tracked = [path.as_posix() for path in (PREFETCH, *INPUT_FILES)]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", *tracked], cwd=root, check=True, stdout=subprocess.DEVNULL
    )
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *tracked], cwd=root, check=False).returncode != 0:
        raise ValueError("commit changes to SFT pipeline inputs before launching")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _entrypoint(output_dir: str):
    dest = Path(output_dir).expanduser().resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("output directory must be outside the checkout")
    if dest.exists():
        raise FileExistsError(f"output directory already exists: {dest}")
    revision = _verified_source(ROOT)
    hashes = _bundle_hashes(ROOT)

    recover = os.environ.get("SHIFTDISPATCH_RECOVER_RUN_ID", "").strip()
    eval_only = os.environ.get("SHIFTDISPATCH_EVAL_ONLY_RUN_ID", "").strip()
    if recover and eval_only:
        raise ValueError("set at most one of SHIFTDISPATCH_RECOVER_RUN_ID or SHIFTDISPATCH_EVAL_ONLY_RUN_ID")
    if recover:
        run_id = _validate_run_id(recover)
        receipt = {"run_id": run_id, "manifest_relpath": f"runs/{run_id}/{ARTIFACT_MANIFEST}"}
    elif eval_only:
        run_id = _validate_run_id(eval_only)
        sys.stdout.write(f"SHIFTDISPATCH_SFT_RUN_ID: {run_id} (eval-only resume)\n")
        sys.stdout.flush()
        receipt = run_parity_and_eval.remote(revision, run_id, hashes)
    else:
        run_id = _new_run_id(revision)
        sys.stdout.write(f"SHIFTDISPATCH_SFT_RUN_ID: {run_id}\n")
        sys.stdout.flush()
        train_receipt = run_sft_train.remote(revision, run_id, hashes)
        if train_receipt.get("status") == "PASS":
            receipt = run_parity_and_eval.remote(revision, run_id, hashes)
        else:
            receipt = {"run_id": run_id, "manifest_relpath": f"runs/{run_id}/{ARTIFACT_MANIFEST}"}

    manifest = json.loads(_read_volume_bytes(receipt["manifest_relpath"]))
    if manifest.get("run_id") != receipt["run_id"]:
        raise ValueError("artifact manifest run_id does not match receipt")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("remote artifact manifest contains no files")
    outputs = {}
    for relpath, meta in files.items():
        if ".." in Path(relpath).parts:
            raise ValueError(f"unsafe relative path in artifact manifest: {relpath}")
        top = Path(relpath).parts[0]
        if top not in DOWNLOAD_ROOT_FILES and top not in DOWNLOAD_SUBDIRS:
            raise ValueError(f"unexpected remote result path: {relpath}")
        content = _read_volume_bytes(f"runs/{receipt['run_id']}/{relpath}")
        if len(content) != meta["size"] or _digest(content) != meta["sha256"]:
            raise ValueError(f"artifact checksum mismatch for {relpath}")
        outputs[relpath] = content

    dest.mkdir(parents=True, exist_ok=False)
    for relpath, content in outputs.items():
        target = dest / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    if "sft_pipeline_failure.json" in outputs:
        raise RuntimeError(f"SFT pipeline stopped; inspect {dest / 'sft_pipeline_failure.json'}")
    required_root = DOWNLOAD_ROOT_FILES - {"sft_pipeline_failure.json"}
    if not required_root <= set(outputs):
        missing = sorted(required_root - set(outputs))
        raise RuntimeError(f"incomplete SFT + parity + eval evidence; missing {missing}")
    validate(_json(dest / "vllm_parity_evidence.json"))
    eval_summary = _json(dest / "summary.json")
    sys.stdout.write(
        f"VLLM_SERVING_PARITY_VALID\n"
        f"SFT_AND_DEV_EVAL_COMPLETE: strict_successes={eval_summary['strict_successes']}/{eval_summary['completions']} "
        f"rate={eval_summary['strict_success_rate']:.4f} output={dest}\n"
    )


def _define_app(sdk):
    global artifact_volume
    application = sdk.App("shiftdispatch-h200-sft-train-and-eval")
    artifact_volume = sdk.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True)

    halo_container = (
        sdk.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .add_local_file(ROOT / PREFETCH, str(REMOTE / PREFETCH), copy=True)
        .run_commands(f"python {REMOTE / PREFETCH} {MODEL_ID} {MODEL_REVISION} {HALO_SNAPSHOT}")
    )
    for path in INPUT_FILES:
        halo_container = halo_container.add_local_file(ROOT / path, str(REMOTE / path), copy=True)
    halo_container = halo_container.env(
        {
            "PYTHONPATH": f"{REMOTE}:/workspace",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "WANDB_MODE": "disabled",
            "HALO_DATA_ROOT": "/tmp/halo-sft-e2e",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )

    vllm_container = (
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
        .add_local_file(ROOT / PREFETCH, str(REMOTE / PREFETCH), copy=True)
        .run_commands(f"{VLLM_PYTHON} {REMOTE / PREFETCH} {MODEL_ID} {MODEL_REVISION} {VLLM_STORE}")
        .env({"PYTHONPATH": str(REMOTE)})
    )
    for path in INPUT_FILES:
        vllm_container = vllm_container.add_local_file(ROOT / path, str(REMOTE / path), copy=True)
    vllm_container = vllm_container.run_commands(
        f"PYTHONPATH={REMOTE} {VLLM_PYTHON} -m competition.infra.modal_sft_train_and_eval --worker stage-tokenizer"
    )

    train_fn = application.function(
        image=halo_container,
        gpu=GPU,
        memory=HOST_MEMORY_MIB,
        timeout=TRAIN_WALL_SECONDS,
        volumes={str(ARTIFACT_MOUNT): artifact_volume},
        block_network=True,
        retries=0,
    )(_run_sft_stage)
    eval_fn = application.function(
        image=vllm_container,
        gpu=GPU,
        memory=HOST_MEMORY_MIB,
        timeout=EVAL_WALL_SECONDS,
        volumes={str(ARTIFACT_MOUNT): artifact_volume},
        block_network=True,
        retries=0,
    )(_run_parity_and_eval_stage)
    entry = application.local_entrypoint()(_entrypoint)
    return application, train_fn, eval_fn, entry


def _worker():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker",
        choices=("stage-tokenizer", "render", "local-logits", "serve", "eval"),
        required=True,
    )
    parser.add_argument("--result", type=Path, required=False)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.worker == "stage-tokenizer":
        _stage_vllm_tokenizer()
        return
    if args.result is None:
        parser.error("--result is required for this worker stage")
    if args.worker == "render":
        output = _render_fixture(VLLM_STORE, REMOTE)
    elif args.worker == "local-logits":
        request, adapter_dir = args.paths
        output = _local_trained_logits(VLLM_STORE, _json(request), adapter_dir)
    elif args.worker == "serve":
        model_path, request, *adapter = args.paths
        output = _serve_vllm(model_path, _json(request), adapter[0] if adapter else None)
    else:
        merged_dir, manifest_path, eval_out = args.paths
        output = _evaluate_merged(merged_dir, manifest_path, eval_out)
    _save(args.result, output)


try:
    import modal
except ModuleNotFoundError:
    modal = None

if modal is not None and __name__ != "__main__":
    app, run_sft_train, run_parity_and_eval, main = _define_app(modal)

if __name__ == "__main__":
    _worker()
