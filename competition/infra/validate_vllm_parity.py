"""Validate vLLM adapter/merged parity evidence for fixed deterministic prompts."""

import argparse
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

MODEL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
LANGUAGE_LAYERS = 34
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
LORA_TARGET = re.compile(
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
LORA_MODULE = re.compile(r"(?:.*\.)?language_model\.layers\.([0-9]+)\.(.+)")
SHA256 = re.compile(r"[a-f0-9]{64}")


def verify_lora_modules(module_names):
    """Verify one module per projection in every layer from the full composite."""
    if len(module_names) != len(set(module_names)):
        raise ValueError("duplicate module inventory entry")
    if not any("vision_tower" in name.split(".") or "pixtral" in name.lower() for name in module_names):
        raise ValueError("full composite inventory must include the vision tower")
    selected = [name for name in module_names if LORA_TARGET.fullmatch(name)]
    expected = {(layer, projection) for layer in range(LANGUAGE_LAYERS) for projection in PROJECTIONS}
    actual = set()
    for name in selected:
        match = LORA_MODULE.fullmatch(name)
        if match is None or any("vision" in part or "pixtral" in part for part in name.lower().split(".")):
            raise ValueError(f"LoRA selected a module outside the language model: {name}")
        actual.add((int(match[1]), match[2]))
    if actual != expected or len(selected) != len(expected):
        raise ValueError("LoRA selection must contain all seven projections exactly once per language layer")
    return sorted(selected)


def _positive_token_ids(value):
    return isinstance(value, list) and bool(value) and all(type(token) is int and token >= 0 for token in value)


def verify_prompt_dates(renders):
    """Verify prompt hashes and token IDs captured on two different host dates."""
    if len(renders) != 2:
        raise ValueError("capture exactly two host-date renders")
    first, second = renders
    dates = [date.fromisoformat(render["host_date"]) for render in renders]
    if dates[0] == dates[1] or any(render["current_date"] != "2026-12-04" for render in renders):
        raise ValueError("use different host dates and the same pinned prompt date")
    if not SHA256.fullmatch(first["prompt_sha256"]) or first["prompt_sha256"] != second["prompt_sha256"]:
        raise ValueError("prompt bytes differ across host dates")
    if not _positive_token_ids(first["token_ids"]) or first["token_ids"] != second["token_ids"]:
        raise ValueError("prompt token IDs differ across host dates")


FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _parse_response(response, *, allow_fenced_json=False):
    text = response
    if allow_fenced_json:
        match = FENCED_JSON.match(text)
        if match is not None:
            text = match.group(1)
    return json.loads(text)


def _actions(output):
    if output["execution_status"] != "NOT_EXECUTED" or not output["actions"]:
        raise ValueError("response is missing the ShiftDispatch recommendation")
    return _canonical_actions(output["actions"])


def _canonical_actions(actions):
    return sorted(
        json.dumps({**action, "evidence_ids": sorted(action["evidence_ids"])}, sort_keys=True) for action in actions
    )


def _verify_logits(row, tolerance):
    token_ids = row["logit_token_ids"]
    if not _positive_token_ids(token_ids) or len(token_ids) != len(set(token_ids)):
        raise ValueError("logit comparison requires a fixed, unique list of vocabulary token IDs")
    ref = row["local_logits"]
    for path in ("adapter", "merged"):
        serving = row[path]["logits"]
        if len(ref) != len(token_ids) or len(serving) != len(ref):
            raise ValueError("logit vector sizes do not match")
        if any(
            not math.isfinite(local) or not math.isfinite(remote) or abs(local - remote) > tolerance
            for local, remote in zip(ref, serving, strict=True)
        ):
            raise ValueError(f"{path} logits differ from local reference beyond the declared tolerance")


def _validated_rows(evidence):
    temperature = evidence.get("temperature")
    if type(temperature) is not int or temperature != 0:
        raise ValueError("parity smoke must use temperature zero")
    if evidence.get("current_date") != "2026-12-04":
        raise ValueError("current_date is not pinned")
    if any(evidence.get(key) != MODEL_REVISION for key in ("model_revision", "tokenizer_revision")):
        raise ValueError("model and tokenizer revisions must match the frozen Hub commit")
    for key in ("engine_revision", "dtype", "logit_protocol_sha256"):
        if not evidence.get(key):
            raise ValueError(f"missing {key}")
    if not SHA256.fullmatch(evidence["logit_protocol_sha256"]):
        raise ValueError("logit protocol SHA-256 is invalid")
    tolerance = evidence["logit_absolute_tolerance"]
    if type(tolerance) not in (float, int) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("logit absolute tolerance must be finite and positive")
    verify_prompt_dates(evidence["host_date_renders"])
    verify_lora_modules(evidence["module_names"])
    rows = evidence.get("rows", [])
    if not rows:
        raise ValueError("no parity rows")
    fixed = evidence["host_date_renders"][0]
    if not any(
        row["adapter"]["prompt_sha256"] == fixed["prompt_sha256"]
        and row["adapter"]["input_token_ids"] == fixed["token_ids"]
        for row in rows
    ):
        raise ValueError("serving rows omit the host-date fixture")
    for row in rows:
        if not SHA256.fullmatch(row["adapter"]["prompt_sha256"]):
            raise ValueError("invalid serving prompt hash")
        if row["adapter"]["prompt_sha256"] != row["merged"]["prompt_sha256"]:
            raise ValueError("prompt bytes differ")
        if row["adapter"]["input_token_ids"] != row["merged"]["input_token_ids"]:
            raise ValueError("input token IDs differ")
        if row["adapter"]["finish_reason"] != row["merged"]["finish_reason"]:
            raise ValueError("finish reason differs")
        if row["adapter"]["finish_reason"] != "stop" or any(
            not _positive_token_ids(row[path]["output_token_ids"]) for path in ("adapter", "merged")
        ):
            raise ValueError("parity requires complete generated tokens")
        _verify_logits(row, tolerance)
    return rows


def validate(evidence):
    """Certify strict serving parity against the gold fixture actions."""
    if evidence.get("parity_mode") != "strict":
        raise ValueError("strict serving parity requires parity_mode='strict'")
    for row in _validated_rows(evidence):
        if row["adapter"]["output_token_ids"] != row["merged"]["output_token_ids"]:
            raise ValueError("output token IDs differ")
        expected = _canonical_actions(row["expected_actions"])
        if any(_actions(_parse_response(row[path]["raw_response"])) != expected for path in ("adapter", "merged")):
            raise ValueError("parsed action differs from fixture gold")


def validate_pre_sft_smoke(evidence):
    """Check Base plus synthetic LoRA agreement before the Base dev baseline."""
    if evidence.get("parity_mode") != "pre_sft":
        raise ValueError("pre-SFT smoke requires parity_mode='pre_sft'")
    for row in _validated_rows(evidence):
        adapter = _parse_response(row["adapter"]["raw_response"], allow_fenced_json=True)
        merged = _parse_response(row["merged"]["raw_response"], allow_fenced_json=True)
        decision = adapter.get("decision")
        if not isinstance(decision, str) or not decision.strip() or decision != merged.get("decision"):
            raise ValueError("adapter and merged decisions are missing or differ")
        if _actions(adapter) != _actions(merged):
            raise ValueError("adapter and merged parsed actions differ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence")
    parser.add_argument("--pre-sft-smoke", action="store_true", help="check Base plus synthetic LoRA agreement only")
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text())
    if args.pre_sft_smoke:
        validate_pre_sft_smoke(evidence)
        sys.stdout.write("VLLM_PRE_SFT_SMOKE_VALID\n")
    else:
        validate(evidence)
        sys.stdout.write("VLLM_SERVING_PARITY_VALID\n")


if __name__ == "__main__":
    main()
