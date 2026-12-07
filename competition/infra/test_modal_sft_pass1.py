"""Validate the owner-run Pass 1 wiring without Modal jobs or a GPU."""

import inspect
import json
import re
from types import SimpleNamespace

import pytest
import yaml

from competition.evaluation.shift_dispatch_scorer import score_response
from competition.infra import modal_sft_pass1 as smoke
from competition.infra.validate_vllm_parity import LANGUAGE_LAYERS, PROJECTIONS


def test_cli_and_training_and_merge_commands(tmp_path):
    assert list(inspect.signature(smoke._entrypoint).parameters) == ["output_dir"]
    config = smoke._runtime_config(smoke.ROOT, tmp_path)
    checkpoint = tmp_path / "checkpoint" / "checkpoint-4"
    train, merge = smoke._commands(config, checkpoint, tmp_path / "merged")
    assert train == ["halo", "launch", "sft", str(config), "-n", "1"]
    assert merge[:3] == ["halo", "run", "merge-peft-adapters"]
    assert merge[merge.index("--adapter_dir") + 1] == str(checkpoint)
    assert merge[merge.index("--output_dir") + 1] == str(tmp_path / "merged")


def test_diagnostic_batch_is_fixed_dated_and_strict_valid(tmp_path):
    config = yaml.safe_load(smoke._runtime_config(smoke.ROOT, tmp_path).read_text())
    local_dataset = tmp_path / "diagnostic.jsonl"
    rows = local_dataset.read_text().splitlines()
    assert config["dataset"] == str(local_dataset)
    assert config["model_name_or_path"] == str(smoke.SNAPSHOT)
    assert config["model_revision"] == smoke.REVISION and config["max_steps"] == 4
    assert config["enable_efficiency_metrics"] is True and config["report_to"] == "none"
    assert len(rows) == 5 and len(set(rows)) == 1
    messages = json.loads(rows[0])["messages"]
    case, _ = smoke._diagnostic(smoke.ROOT)
    assert [row["role"] for row in messages] == ["system", "user", "assistant"]
    assert "current_date: 2026-12-04" in messages[0]["content"].splitlines()
    assert score_response(messages[-1]["content"], case)["success"] is True
    assert score_response("not JSON", case)["success"] is False


def test_regex_targets_exactly_238_language_projections():
    config = yaml.safe_load((smoke.ROOT / smoke.CFG).read_text())
    pattern = re.compile(config["lora_target_modules"])
    targets = [
        f"model.{tower}.layers.{layer}.{projection}"
        for tower in ("language_model", "vision_tower")
        for layer in range(LANGUAGE_LAYERS)
        for projection in PROJECTIONS
    ]
    selected = [target for target in targets if pattern.fullmatch(target)]
    assert len(selected) == 238 and all(".language_model." in target for target in selected)


def _state(losses):
    return {
        "global_step": 4,
        "log_history": [
            {"step": step, "loss": loss, "step_time_seconds": 0.25} for step, loss in enumerate(losses, 1)
        ],
    }


def test_step_loss_gate_counts_all_steps_and_carries_profile():
    evidence = smoke._loss_evidence(_state([2.0, 1.0, 1.5, 0.5]))
    assert [row["step"] for row in evidence] == [1, 2, 3, 4]
    assert evidence[-1]["step_time_seconds"] == 0.25


@pytest.mark.parametrize(
    ("losses", "message"),
    [
        ([2.0, 1.0, 1.5], "per-step losses"),
        ([2.0, 1.0, 1.5, float("nan")], "nonfinite"),
        ([2.0, 1.0, 1.5, 2.0], "did not improve"),
        ([2.0, 1.0, 1.5, True], "nonfinite"),
    ],
)
def test_step_loss_gate_rejects_incomplete_invalid_or_nonimproving_runs(losses, message):
    with pytest.raises(ValueError, match=message):
        smoke._loss_evidence(_state(losses))


def test_snapshot_requires_all_three_tokenizer_hashes(tmp_path):
    evaluation = tmp_path / smoke.EVAL
    evaluation.mkdir(parents=True)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    pins = {
        "model_id": smoke.MODEL_ID,
        "revision": smoke.REVISION,
        "tokenizer_revision": smoke.REVISION,
        "chat_template_revision": smoke.REVISION,
        "current_date": smoke.CURRENT_DATE,
    }
    for filename, key in (
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        path = snapshot / filename
        path.write_text(filename)
        pins[key] = smoke._sha(path)
    (snapshot / "model.safetensors").touch()
    (evaluation / "model_pins.json").write_text(json.dumps(pins))
    assert len(smoke._verify_snapshot(tmp_path, snapshot)) == 3
    (snapshot / "chat_template.jinja").write_text("changed")
    with pytest.raises(ValueError, match="chat_template.jinja"):
        smoke._verify_snapshot(tmp_path, snapshot)


def test_owner_entrypoint_preserves_failure_report(tmp_path, monkeypatch):
    path = tmp_path / "outside"
    monkeypatch.setattr(smoke, "_verified_source", lambda root: "test-commit")
    monkeypatch.setattr(smoke, "_bundle_hashes", lambda root: {"payload": "test-hash"})

    def pretend_remote(revision, bundle):
        assert revision == "test-commit" and bundle == {"payload": "test-hash"}
        return {
            "train.log": b"fake diagnostic failure\n",
            "sft_pass1_evidence.json": b'{"status":"FAIL","stage":"loss_and_adapter","error":"no loss drop"}\n',
        }

    monkeypatch.setattr(smoke, "remote_sft_pass1", SimpleNamespace(remote=pretend_remote), raising=False)
    with pytest.raises(RuntimeError, match="no loss drop"):
        smoke._entrypoint(str(path))
    assert json.loads((path / "sft_pass1_evidence.json").read_text())["status"] == "FAIL"
    assert (path / "train.log").exists()
