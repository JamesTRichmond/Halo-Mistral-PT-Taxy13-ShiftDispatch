"""Exercise failure boundaries without claiming sandbox or serving execution."""

import json
from copy import deepcopy

import pytest

from competition.infra import validate_mbpp_sandbox as mbpp
from competition.infra import validate_vllm_parity as vllm


def test_mbpp_requires_mount_controls_and_all_references():
    evidence = dict.fromkeys(mbpp.REQUIRED_TRUE, True)
    evidence.update(
        image_digest="fixture",
        launcher_revision="fixture",
        captured_utc="2026-12-06T00:00:00Z",
        reference_manifest_sha256="a" * 64,
        mount_isolation={"host_mounts_absent": True, "root_read_only": True, "scratch_isolated_per_task": True},
        reference_solutions_passed={"tested": 427, "passed": 427},
    )
    mbpp.validate(evidence)
    with pytest.raises(ValueError, match="references"):
        mbpp.validate({**evidence, "reference_solutions_passed": {"tested": 427, "passed": 426}})
    with pytest.raises(ValueError, match="host_mounts_absent"):
        mbpp.validate({**evidence, "mount_isolation": {"root_read_only": True, "scratch_isolated_per_task": True}})


@pytest.fixture
def parity_evidence():
    action = {
        "action_id": "REASSIGN_JOB",
        "job_id": "JOB-1",
        "technician_id": "MORGAN",
        "proposed_start": None,
        "evidence_ids": ["EPA-608", "EMP-AUTH"],
    }
    served = {
        "prompt_sha256": "a" * 64,
        "input_token_ids": [1, 2],
        "output_token_ids": [4, 5],
        "finish_reason": "stop",
        "raw_response": json.dumps({"execution_status": "NOT_EXECUTED", "actions": [action]}),
        "logits": [1.0625, 2],
    }
    return {
        "temperature": 0,
        "current_date": "2026-12-04",
        "model_revision": vllm.MODEL_REVISION,
        "tokenizer_revision": vllm.MODEL_REVISION,
        "engine_revision": "fixture",
        "dtype": "bfloat16",
        "logit_protocol_sha256": "b" * 64,
        "logit_absolute_tolerance": 0.125,
        "host_date_renders": [
            {
                "current_date": "2026-12-04",
                "host_date": host_date,
                "prompt_sha256": served["prompt_sha256"],
                "token_ids": served["input_token_ids"],
            }
            for host_date in ("2026-12-05", "2026-12-06")
        ],
        "module_names": [
            f"model.language_model.layers.{layer}.{projection}"
            for layer in range(vllm.LANGUAGE_LAYERS)
            for projection in vllm.PROJECTIONS
        ]
        + ["model.vision_tower.layers.0.self_attn.q_proj"],
        "rows": [
            {
                "adapter": served,
                "merged": deepcopy(served),
                "expected_actions": [action],
                "local_logits": [1, 2],
                "logit_token_ids": [3, 7],
            }
        ],
    }


def test_parity_accepts_complete_synthetic_record(parity_evidence):
    vllm.validate(parity_evidence)


@pytest.mark.parametrize("temperature", [False, True, 0.0])
def test_parity_requires_integer_zero_temperature(parity_evidence, temperature):
    parity_evidence["temperature"] = temperature
    with pytest.raises(ValueError, match="temperature zero"):
        vllm.validate(parity_evidence)


def test_parity_rejects_host_date_token_drift(parity_evidence):
    parity_evidence["host_date_renders"][1]["token_ids"] = [1, 3]
    with pytest.raises(ValueError, match="token IDs differ across host dates"):
        vllm.validate(parity_evidence)


@pytest.mark.parametrize("unsafe", [False, True])
def test_parity_rejects_missing_or_vision_lora_matches(parity_evidence, unsafe):
    names = parity_evidence["module_names"]
    if unsafe:
        names.append("model.vision_tower.language_model.layers.0.self_attn.q_proj")
    else:
        names.pop(0)
    with pytest.raises(ValueError, match="LoRA"):
        vllm.validate(parity_evidence)


@pytest.mark.parametrize("logit", [float("nan"), 1.25])
def test_parity_rejects_bad_logits(parity_evidence, logit):
    parity_evidence["rows"][0]["merged"]["logits"][0] = logit
    with pytest.raises(ValueError, match="beyond the declared tolerance"):
        vllm.validate(parity_evidence)


def test_parity_rejects_wrong_fixture_action(parity_evidence):
    action = {**parity_evidence["rows"][0]["expected_actions"][0], "technician_id": "WRONG"}
    parity_evidence["rows"][0]["merged"]["raw_response"] = json.dumps(
        {"execution_status": "NOT_EXECUTED", "actions": [action]}
    )
    with pytest.raises(ValueError, match="parsed action differs"):
        vllm.validate(parity_evidence)


def test_parity_pre_sft_accepts_bf16_token_drift_and_fenced_matching_actions(parity_evidence):
    parity_evidence["parity_mode"] = "pre_sft"
    row = parity_evidence["rows"][0]
    row["merged"]["output_token_ids"] = [4, 9, 10]
    base_action = {**row["expected_actions"][0], "action_id": "NO_CHANGE"}
    payload = json.dumps({"decision": "PERMITTED", "execution_status": "NOT_EXECUTED", "actions": [base_action]})
    row["adapter"]["raw_response"] = f"```json\n{payload}\n```"
    row["merged"]["raw_response"] = f"```json\n{payload}\n```"
    vllm.validate(parity_evidence)


def test_parity_pre_sft_rejects_divergent_serving_actions(parity_evidence):
    parity_evidence["parity_mode"] = "pre_sft"
    row = parity_evidence["rows"][0]
    other = {**row["expected_actions"][0], "action_id": "NO_CHANGE"}
    row["merged"]["raw_response"] = json.dumps({"execution_status": "NOT_EXECUTED", "actions": [other]})
    with pytest.raises(ValueError, match="adapter and merged parsed actions differ"):
        vllm.validate(parity_evidence)


def test_parity_rejects_unknown_mode(parity_evidence):
    parity_evidence["parity_mode"] = "bogus"
    with pytest.raises(ValueError, match="unsupported parity_mode"):
        vllm.validate(parity_evidence)
