"""Offline verification of ShiftDispatch SFT training, volume transport, and strict post-SFT parity."""

import hashlib
import inspect
import json
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import yaml

from competition.infra import modal_h200_gate1b as gate1b
from competition.infra import modal_sft_pass1 as pass1
from competition.infra import modal_sft_train_and_eval as pipeline
from competition.infra import validate_vllm_parity as vllm


def test_entrypoint_accepts_only_output_dir():
    assert list(inspect.signature(pipeline._entrypoint).parameters) == ["output_dir"]


def test_system_message_bytes_match_across_training_parity_and_evaluation():
    builder = pipeline._load_dataset_builder(pipeline.ROOT)
    training_system = builder.canonical_system_message(pipeline.ROOT)
    _, pass1_messages = pass1._diagnostic(pass1.ROOT)

    eval_dir = pipeline.ROOT / "competition/evaluation"
    pins = json.loads((eval_dir / "model_pins.json").read_text(encoding="utf-8"))
    raw_system = (eval_dir / pins["system_message_file"]).read_text(encoding="utf-8")
    raw_schema = (eval_dir / "shift_dispatch_output.schema.json").read_text(encoding="utf-8")
    eval_system = f"{raw_system}\nOutput schema:\n{raw_schema}"

    assert training_system == eval_system
    assert pass1_messages[0]["content"] == eval_system
    assert "current_date: 2026-12-04" in training_system.splitlines()


def test_sft_recipe_aligns_with_corpus_column_and_language_lora_regex(tmp_path):
    builder = pipeline._load_dataset_builder(pipeline.ROOT)
    corpus_dir = tmp_path / "corpus"
    builder.export_verified_dataset(corpus_dir, corpus=False, root=pipeline.ROOT)
    out_yaml = tmp_path / "runtime.yaml"
    cfg = pipeline._prepare_runtime_sft_config(
        pipeline.ROOT,
        pipeline.HALO_SNAPSHOT,
        corpus_dir / "conversations.jsonl",
        tmp_path / "ckpts",
        out_yaml,
    )
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert cfg == loaded
    assert loaded["conversation_field"] == "prompt"
    assert loaded["lora_target_modules"] == vllm.LORA_TARGET.pattern
    assert loaded["assistant_message_template"] == "[/INST]"
    assert loaded["max_length"] == 4096
    assert loaded["report_to"] == "none" and loaded["push_to_hub"] is False

    bad_conv = tmp_path / "bad.jsonl"
    bad_conv.write_text('{"messages": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="conversation_field"):
        pipeline._prepare_runtime_sft_config(
            pipeline.ROOT,
            pipeline.HALO_SNAPSHOT,
            bad_conv,
            tmp_path / "ckpts2",
            tmp_path / "runtime2.yaml",
        )


def test_resolve_checkpoint_loss_gate_and_hf_adapter_export(tmp_path):
    ckpts = tmp_path / "checkpoints"
    step_dir = ckpts / "checkpoint-159"
    step_dir.mkdir(parents=True)
    state = {
        "global_step": 159,
        "max_steps": 159,
        "log_history": [
            {"step": 1, "loss": 1.62, "grad_norm": 0.8},
            {"step": 80, "loss": 0.41, "grad_norm": 0.4},
            {"step": 159, "loss": 0.09, "grad_norm": 0.1},
        ],
    }
    (step_dir / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
    (step_dir / "optimizer.pt").write_bytes(b"opt")
    (step_dir / "rng_state.pth").write_bytes(b"rng")
    (step_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (step_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(pipeline.HALO_SNAPSHOT), "r": 16}),
        encoding="utf-8",
    )

    resolved, loaded_state = pipeline._resolve_final_checkpoint(ckpts)
    assert resolved == step_dir
    losses = pipeline._verify_training_loss(loaded_state)
    assert [row["step"] for row in losses] == [1, 80, 159]

    hf_dir = tmp_path / "hf_adapter"
    pipeline._export_hf_ready_adapter(step_dir, hf_dir)
    assert not (hf_dir / "trainer_state.json").exists()
    assert not (hf_dir / "optimizer.pt").exists()
    assert not (hf_dir / "rng_state.pth").exists()
    hf_cfg = json.loads((hf_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert hf_cfg["base_model_name_or_path"] == pipeline.MODEL_ID
    assert hf_cfg["revision"] == pipeline.MODEL_REVISION


def test_both_modal_images_prefetch_before_inputs_and_block_network():
    sdk = Mock()
    halo_img = Mock()
    vllm_img = Mock()
    for img in (halo_img, vllm_img):
        for method in (img.entrypoint, img.run_commands, img.add_local_file, img.env):
            method.return_value = img
    sdk.Image.from_registry.side_effect = [halo_img, vllm_img]

    pipeline._define_app(sdk)
    sdk.Volume.from_name.assert_called_once_with(pipeline.ARTIFACT_VOLUME_NAME, create_if_missing=True)

    halo_prefetch = call.run_commands(
        f"python {pipeline.REMOTE / pipeline.PREFETCH} {pipeline.MODEL_ID} {pipeline.MODEL_REVISION} {pipeline.HALO_SNAPSHOT}"
    )
    h_calls = halo_img.method_calls
    h_idx = h_calls.index(halo_prefetch)
    assert [c for c in h_calls[:h_idx] if c[0] == "add_local_file"] == [
        call.add_local_file(pipeline.ROOT / pipeline.PREFETCH, str(pipeline.REMOTE / pipeline.PREFETCH), copy=True)
    ]

    vllm_prefetch = call.run_commands(
        f"{pipeline.VLLM_PYTHON} {pipeline.REMOTE / pipeline.PREFETCH} {pipeline.MODEL_ID} {pipeline.MODEL_REVISION} {pipeline.VLLM_STORE}"
    )
    v_calls = vllm_img.method_calls
    v_idx = v_calls.index(vllm_prefetch)
    assert vllm_prefetch == call.run_commands(
        f"{gate1b.VLLM_PYTHON} {gate1b.REMOTE / gate1b.PREFETCH} {gate1b.MODEL_ID} {gate1b.MODEL_REVISION} {gate1b.STORE}"
    )
    assert [c for c in v_calls[:v_idx] if c[0] == "add_local_file"] == [
        call.add_local_file(pipeline.ROOT / pipeline.PREFETCH, str(pipeline.REMOTE / pipeline.PREFETCH), copy=True)
    ]

    fn_calls = sdk.App.return_value.function.call_args_list
    assert len(fn_calls) == 2
    for fn in fn_calls:
        assert fn.kwargs["block_network"] is True
        assert fn.kwargs["retries"] == 0
        assert fn.kwargs["gpu"] == "H200"
        assert fn.kwargs["volumes"] == {str(pipeline.ARTIFACT_MOUNT): sdk.Volume.from_name.return_value}


def test_end_to_end_volume_transport_emits_strict_valid_vllm_parity(tmp_path, monkeypatch, capsys):
    mount = tmp_path / "vol"
    commits = []
    reloads = []

    class FakeVolume:
        def commit(self):
            commits.append(True)

        def reload(self):
            reloads.append(True)

        def read_file(self, relpath):
            yield (mount / relpath).read_bytes()

    vol = FakeVolume()
    monkeypatch.setattr(pipeline, "ARTIFACT_MOUNT", mount)
    monkeypatch.setattr(pipeline, "artifact_volume", vol)
    monkeypatch.setattr(pipeline, "REMOTE", pipeline.ROOT)
    monkeypatch.setattr(pipeline, "_verify_snapshot", lambda *a, **k: {"tokenizer.json": "ok"})
    monkeypatch.setattr(pipeline.subprocess, "check_output", lambda *a, **k: "NVIDIA H200, 143771, 140000\n")

    def fake_train_subprocess(cmd, **kwargs):
        if cmd[:3] == ["halo", "launch", "sft"]:
            cfg = yaml.safe_load(Path_type(cmd[3]).read_text(encoding="utf-8"))
            ckpt = Path_type(cfg["output_dir"]) / "checkpoint-159"
            ckpt.mkdir(parents=True)
            (ckpt / "trainer_state.json").write_text(
                json.dumps(
                    {
                        "global_step": 159,
                        "max_steps": 159,
                        "log_history": [{"step": 1, "loss": 1.8}, {"step": 159, "loss": 0.08}],
                    }
                ),
                encoding="utf-8",
            )
            (ckpt / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": str(pipeline.HALO_SNAPSHOT),
                        "target_modules": vllm.LORA_TARGET.pattern,
                        "r": 16,
                    }
                ),
                encoding="utf-8",
            )
            (ckpt / "adapter_model.safetensors").write_bytes(b"fake-trained-adapter-bytes")
        elif cmd[:3] == ["halo", "run", "merge-peft-adapters"]:
            out = Path_type(cmd[cmd.index("--output_dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "config.json").write_text(json.dumps({"model_type": "mistral3"}), encoding="utf-8")
            (out / "model.safetensors").write_bytes(b"fake-merged-safetensors")
        return SimpleNamespace(returncode=0)

    Path_type = type(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "_verify_saved_adapter",
        lambda path, base: {
            "sha256": hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest(),
            "projections": 238,
            "lora_r": 16,
        },
    )
    monkeypatch.setattr(pipeline.subprocess, "run", fake_train_subprocess)

    bundle = pipeline._bundle_hashes(pipeline.ROOT)
    train_receipt = pipeline._run_sft_stage("deadbeef1234", "run-e2e-1", bundle)
    assert train_receipt["status"] == "PASS"

    _, gold_actions = pipeline._prompt_fixture(pipeline.ROOT)
    gold_response = json.dumps(
        {
            "schema_version": 1,
            "case_id": "DEV-MORGAN-A",
            "decision": "PERMITTED",
            "execution_status": "NOT_EXECUTED",
            "actions": gold_actions,
            "blockers": [],
            "required_approvals": [],
            "missing_facts": [],
            "explanation": "Recommend REASSIGN_JOB for JOB-01 to MORGAN per RECORD-A; not executed.",
        },
        separators=(",", ":"),
    )
    prompt_sha = "c" * 64
    in_ids = [1, 2, 3, 4]
    out_ids = [10, 20, 30]
    modules = [
        f"model.language_model.layers.{layer}.{proj}"
        for layer in range(vllm.LANGUAGE_LAYERS)
        for proj in vllm.PROJECTIONS
    ] + ["model.vision_tower.layers.0.self_attn.q_proj"]

    def fake_worker(python, stage, output, *args, timezone=None, log=None):
        if log is not None:
            log.write_text(f"{stage} worker ok\n", encoding="utf-8")
        if stage == "render":
            host_date = "2026-12-08" if timezone == "Pacific/Kiritimati" else "2026-12-07"
            payload = {
                "host_date": host_date,
                "host_timezone": timezone,
                "current_date": "2026-12-04",
                "prompt_text": "rendered",
                "prompt_sha256": prompt_sha,
                "token_ids": in_ids,
            }
        elif stage == "local-logits":
            adapter_dir = args[1]
            payload = {
                "module_names": modules,
                "local_logits": [1.0] * len(pipeline.TOKEN_IDS),
                "adapter_sha256": hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
            }
        elif stage == "serve":
            payload = {
                "prompt_sha256": prompt_sha,
                "input_token_ids": in_ids,
                "output_token_ids": deepcopy(out_ids),
                "finish_reason": "stop",
                "raw_response": gold_response,
                "logits": [1.03125] * len(pipeline.TOKEN_IDS),
            }
        else:
            eval_out = args[2]
            eval_out.mkdir(parents=True, exist_ok=True)
            summary = {"completions": 180, "strict_successes": 162, "strict_success_rate": 0.9}
            (eval_out / "run.json").write_text("{}\n", encoding="utf-8")
            (eval_out / "responses.jsonl").write_text("{}\n", encoding="utf-8")
            (eval_out / "scores.jsonl").write_text("{}\n", encoding="utf-8")
            (eval_out / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
            payload = {**summary, "failure_stages": {"JSON": 0}}
        output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return payload

    monkeypatch.setattr(pipeline, "_run_worker", fake_worker)
    monkeypatch.setattr(pipeline.subprocess, "check_output", lambda *a, **k: "NVIDIA H200\n")
    eval_receipt = pipeline._run_parity_and_eval_stage("deadbeef1234", "run-e2e-1", bundle)
    assert reloads == [True] and len(commits) == 2

    monkeypatch.setattr(pipeline, "_verified_source", lambda root: "deadbeef1234")
    monkeypatch.setattr(pipeline, "run_sft_train", SimpleNamespace(remote=lambda *a: train_receipt), raising=False)
    monkeypatch.setattr(
        pipeline, "run_parity_and_eval", SimpleNamespace(remote=lambda *a: eval_receipt), raising=False
    )
    downloaded = tmp_path / "local-sft-out"
    pipeline._entrypoint(str(downloaded))
    stdout = capsys.readouterr().out
    assert "VLLM_SERVING_PARITY_VALID" in stdout
    assert "strict_successes=162/180" in stdout
    assert (downloaded / "hf_adapter/adapter_model.safetensors").is_file()
    assert (downloaded / "dataset/conversations.jsonl").is_file()

    # Also invoke the standalone CLI validator in strict mode (no --pre-sft-smoke flag)
    monkeypatch.setattr(sys, "argv", ["validate_vllm_parity", str(downloaded / "vllm_parity_evidence.json")])
    vllm.main()
    assert capsys.readouterr().out == "VLLM_SERVING_PARITY_VALID\n"
