"""Test launcher boundaries and evidence contracts without contacting Modal."""

import errno
import hashlib
import inspect
import json
import sys
from fnmatch import fnmatchcase
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from competition.infra import modal_h200_gate1b as h200
from competition.infra import modal_mbpp_probe as mbpp
from competition.infra import prefetch_h200_snapshot


def test_cli_accepts_only_the_requested_output_parameter():
    for launcher in (mbpp, h200):
        (parameter,) = inspect.signature(launcher._entrypoint).parameters.values()
        assert parameter.name == "output_dir"
        assert parameter.annotation is str
        assert parameter.default is inspect.Parameter.empty


def test_h200_snapshot_layer_precedes_launcher_and_manifest():
    sdk = Mock()
    image = sdk.Image.from_registry.return_value
    for method in (image.entrypoint, image.run_commands, image.add_local_file, image.env):
        method.return_value = image
    h200._define_app(sdk)
    expected_download = call.run_commands(
        f"{h200.VLLM_PYTHON} {h200.REMOTE / h200.PREFETCH} {h200.MODEL_ID} {h200.MODEL_REVISION} {h200.STORE}"
    )
    calls = image.method_calls
    split = calls.index(expected_download)
    early_copies = [step for step in calls[:split] if step[0] == "add_local_file"]
    assert early_copies == [
        call.add_local_file(h200.ROOT / h200.PREFETCH, str(h200.REMOTE / h200.PREFETCH), copy=True)
    ]
    late_copies = [step.args[0] for step in calls[split + 1 :] if step[0] == "add_local_file"]
    assert late_copies == [h200.ROOT / path for path in h200.INPUT_FILES]
    assert calls[-1] == call.run_commands(
        f"PYTHONPATH={h200.REMOTE} {h200.VLLM_PYTHON} -m competition.infra.modal_h200_gate1b --worker stage-tokenizer"
    )


def test_h200_snapshot_contains_only_hf_weights_and_required_assets(monkeypatch):
    download = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    prefetch_h200_snapshot.main(h200.MODEL_ID, h200.MODEL_REVISION, h200.STORE)
    args, kwargs = download.call_args
    assert args == (h200.MODEL_ID,)
    assert kwargs["revision"] == h200.MODEL_REVISION and kwargs["local_dir"] == h200.STORE
    assert kwargs["token"] is False
    files = (
        "config.json",
        "model-00001-of-00004.safetensors",
        "model.safetensors.index.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    for name in (*files, "params.json", "consolidated.safetensors", "tekken.json"):
        assert any(fnmatchcase(name, pattern) for pattern in kwargs["allow_patterns"]) == (name in files)


@pytest.mark.parametrize("with_adapter", [True, False])
def test_serving_uses_one_hf_architecture_for_text_parity(tmp_path, monkeypatch, with_adapter):
    ids = [1, 42]
    request = {"prompt_text": "fixture", "prompt_sha256": h200._digest(b"fixture"), "token_ids": ids}
    llm = Mock()
    engine = llm.return_value
    engine.llm_engine.model_config.hf_config.architectures = ["Mistral3ForConditionalGeneration"]
    engine.llm_engine.model_config.supports_multimodal_inputs = False
    engine.get_tokenizer.return_value.encode.return_value = ids
    logits = {token: SimpleNamespace(logprob=0.5) for token in h200.TOKEN_IDS}
    answer = SimpleNamespace(token_ids=[7], finish_reason="stop", text="{}", logprobs=[logits])
    engine.generate.return_value = [SimpleNamespace(prompt_token_ids=ids, outputs=[answer])]
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(__version__=h200.VLLM_VERSION, LLM=llm, SamplingParams=dict)
    )
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=Mock()))
    monkeypatch.setattr(h200, "version", lambda _: "test")
    model = h200.STORE if with_adapter else tmp_path / "merged"
    adapter = tmp_path / "adapter" if with_adapter else None
    row = h200._serve(model, request, adapter)
    opts = llm.call_args.kwargs
    assert (opts["config_format"], opts["load_format"], opts["tokenizer_mode"]) == ("hf", "safetensors", "hf")
    assert opts["limit_mm_per_prompt"] == {"image": 0}
    assert (opts["model"], opts["tokenizer"], opts["enable_lora"]) == (str(model), str(h200.STORE), with_adapter)
    assert row["input_token_ids"] == ids and row["logits"] == [0.5] * len(h200.TOKEN_IDS)
    assert row["serving_architecture"] == "Mistral3ForConditionalGeneration"
    engine.get_tokenizer.return_value.encode.assert_called_once_with("fixture", add_special_tokens=False)
    engine.get_tokenizer.return_value.encode.return_value = [999]
    engine.generate.reset_mock()
    with pytest.raises(ValueError, match="serving tokenizer"):
        h200._serve(model, request, adapter)
    engine.generate.assert_not_called()


def test_output_path_rejects_checkout_before_launch(tmp_path, monkeypatch):
    for launcher in (mbpp, h200):
        monkeypatch.setattr(launcher, "ROOT", tmp_path)
        with pytest.raises(ValueError, match="outside the checkout"):
            launcher._entrypoint(str(tmp_path / "inside"))
    assert not (tmp_path / "inside").exists()


def test_mbpp_command_pins_the_scratch_mount_and_process_namespace():
    cmd = mbpp._sandbox_command()
    size = cmd.index("--size")
    assert cmd[size : size + 6] == ["--size", str(64 * 1024**2), "--perms", "01777", "--tmpfs", "/tmp"]
    assert {"--unshare-pid", "--disable-userns", "--die-with-parent", "--remount-ro"} <= set(cmd)
    assert mbpp.SANDBOX_CPU == (1.0, 1.0)
    assert mbpp.SANDBOX_MEMORY == (1024, 1024)
    assert mbpp.SANDBOX_RUNTIME == "vm"


@pytest.fixture
def reference_file(tmp_path, monkeypatch):
    path = tmp_path / "references.json"
    rows = [
        {"task_id": index, "imports": [], "code": "def value(): return 7", "tests": ["assert value() == 7"]}
        for index in range(427)
    ]
    raw = json.dumps(rows).encode()
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(mbpp, "REFERENCES", path)
    return path


def test_mbpp_invoke_drops_outer_credentials_before_exec(monkeypatch):
    popen = Mock()
    process = popen.return_value.__enter__ = Mock()
    popen.return_value.__exit__ = Mock(return_value=False)
    process.return_value.communicate.return_value = ("ok", "")
    process.return_value.returncode = 0
    monkeypatch.setattr(mbpp.subprocess, "Popen", popen)

    assert mbpp._invoke("pass")[:3] == ("pass", "ok", "")
    kwargs = popen.call_args.kwargs
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"], kwargs["cwd"]) == (65534, 65534, [], "/")
    command = popen.call_args.args[0]
    assert command[0] == "bwrap"
    assert command[command.index("--uid") + 1] == command[command.index("--gid") + 1] == "65534"


@pytest.mark.parametrize(
    ("enforced", "real_uid", "cap_effective", "expected"),
    [
        (True, 65534, "0000000000000000", True),
        (False, 65534, "0000000000000000", False),
        (True, 0, "0000000000000000", False),
        (True, 65534, "0000000000000001", False),
    ],
)
def test_mbpp_process_limit_checks_identity_with_nested_mapping(enforced, real_uid, cap_effective, expected):
    namespace = {"SANDBOX_UID": mbpp.SANDBOX_UID}
    exec(mbpp._PROCESS_LIMIT_PROBE, namespace)  # noqa: S102
    diagnostics = {"real_uid": real_uid}
    uid_map = "65534 0 1"
    assert namespace["verify_process_identity"](enforced, diagnostics, uid_map, cap_effective) is expected
    assert diagnostics == {"real_uid": real_uid, "uid_map": uid_map, "cap_effective": cap_effective}


def test_failed_boundary_never_executes_reference_code(reference_file, monkeypatch):
    monkeypatch.setattr(mbpp, "_check_boundaries", lambda: (_ for _ in ()).throw(RuntimeError("cgroup not visible")))
    monkeypatch.setattr(mbpp, "_invoke", lambda _: pytest.fail("reference launched without controls"))
    evidence = mbpp._run_probe("im-fixture", "revision")
    assert evidence["reference_solutions_passed"] == {"tested": 0, "passed": 0}
    assert "cgroup not visible" in evidence["error"]


@pytest.mark.parametrize(
    ("starts", "exited", "enforced"), [(33, 0, False), (32, 0, False), (31, 1, False), (31, 0, True)]
)
def test_mbpp_process_limit_uses_concurrent_children(starts, exited, enforced, reference_file, monkeypatch):
    children = [Mock() for _ in range(starts)]
    for index, child in enumerate(children):
        child.poll.return_value = 0 if index < exited else None
    popen = Mock(side_effect=[*children, BlockingIOError(errno.EAGAIN, "process limit")])
    resource = SimpleNamespace(RLIMIT_NPROC=6, getrlimit=Mock(return_value=(32, 32)))
    fake_os = SimpleNamespace(pipe=lambda: (10, 11), close=Mock(), getuid=lambda: 65534)
    namespace = {
        "errno": errno,
        "os": fake_os,
        "resource": resource,
        "subprocess": SimpleNamespace(Popen=popen),
        "sys": sys,
    }
    exec(mbpp._PROCESS_LIMIT_PROBE, namespace)  # noqa: S102
    result, diagnostics = namespace["probe_process_limit"]()
    assert result is enforced
    assert diagnostics["rlimit_nproc"] == [32, 32]
    assert diagnostics["children_started"] == starts
    assert diagnostics["children_live"] == starts - exited
    assert popen.call_count == min(starts + 1, 33)
    assert all(c.kwargs["stdin"] == 10 and "os.read(0, 1)" in c.args[0][-1] for c in popen.call_args_list)
    assert fake_os.close.call_args_list == [call(11), call(10)]
    assert all(child.wait.call_count == 1 for child in children)

    evidence = {
        **dict.fromkeys(mbpp.REQUIRED_TRUE, True),
        "process_limit_enforced": result,
        "process_limit_diagnostics": diagnostics,
        "mount_isolation": {
            "host_mounts_absent": True,
            "root_read_only": True,
            "scratch_isolated_per_task": True,
        },
    }
    monkeypatch.setattr(mbpp, "_check_boundaries", lambda: evidence)
    if not enforced:
        invoke = Mock(side_effect=AssertionError("reference launched without process limit"))
        monkeypatch.setattr(mbpp, "_invoke", invoke)
        rejected = mbpp._run_probe("im-fixture", "revision")
        assert rejected["error"] == "one or more sandbox boundaries failed"
        assert rejected["process_limit_enforced"] is False
        assert rejected["reference_solutions_passed"] == {"tested": 0, "passed": 0}
        invoke.assert_not_called()
        with pytest.raises(ValueError, match="process_limit_enforced"):
            mbpp.validate({**rejected, "reference_solutions_passed": {"tested": 427, "passed": 427}})
    else:
        monkeypatch.setattr(mbpp, "_invoke", lambda _: ("pass", "", "", 0.01, []))
        mbpp.validate(mbpp._run_probe("im-fixture", "revision"))


def test_all_reference_records_are_wired_to_validator(reference_file, monkeypatch):
    controls = {
        **dict.fromkeys(mbpp.REQUIRED_TRUE, True),
        "mount_isolation": {"host_mounts_absent": True, "root_read_only": True, "scratch_isolated_per_task": True},
    }
    calls = []
    monkeypatch.setattr(mbpp, "_check_boundaries", lambda: controls)

    def invoke(source):
        assert "def value(): return 7" in source and "assert value() == 7" in source
        calls.append(source)
        return "pass", "", "", 0.01, []

    monkeypatch.setattr(mbpp, "_invoke", invoke)
    evidence = mbpp._run_probe("im-fixture", "revision")
    assert len(calls) == 427
    assert evidence["reference_solutions_passed"] == {"tested": 427, "passed": 427}
    mbpp.validate(evidence)


def test_dev_report_joins_seeds_and_families():
    manifest = h200._json(h200.ROOT / h200.DEV)
    records = [
        {
            "case_id": row["case"]["case_id"],
            "seed": seed,
            "success": seed != 43,
            "stage": "STRICT_SUCCESS" if seed != 43 else "TRUNCATED",
        }
        for row in manifest["cases"]
        for seed in (17, 43, 101)
    ]
    summary = {"strict_successes": 120, "strict_success_rate": 120 / 180}
    report = h200._summarize_dev(manifest, records, summary, {"device": "H200"})
    assert report["strict_successes"] == 120
    assert report["failure_stages"]["TRUNCATED"] == 60
    assert len(report["per_constraint_family"]) == 7
    assert report["dev_base_ceiling_signal"] is False
    assert h200._prompt_fixture(h200.ROOT)[1][0]["technician_id"] == "MORGAN"
    with pytest.raises(ValueError, match="duplicate"):
        h200._summarize_dev(manifest, [*records[:-1], records[0]], summary, {})


def test_mbpp_entrypoint_builds_image_instead_of_hydrating(tmp_path, monkeypatch):
    built = SimpleNamespace(object_id="im-built-123")
    controls = {
        **dict.fromkeys(mbpp.REQUIRED_TRUE, True),
        "image_digest": built.object_id,
        "launcher_revision": "deadbeef",
        "captured_utc": "2026-12-07T00:00:00Z",
        "reference_manifest_sha256": "a" * 64,
        "mount_isolation": {"host_mounts_absent": True, "root_read_only": True, "scratch_isolated_per_task": True},
        "reference_solutions_passed": {"tested": 427, "passed": 427},
    }
    captured = {}

    class FakeImage:
        def hydrate(self):
            raise AssertionError("hydrate() must not be called on unbuilt Sandbox image")

        def build(self, application):
            captured["built_app"] = application
            return built

    class FakeSandbox:
        stdout = SimpleNamespace(read=lambda: json.dumps(controls))
        stderr = SimpleNamespace(read=lambda: "")

        def wait(self):
            captured["waited"] = True

        def terminate(self):
            captured["terminated"] = True

    def fake_create(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeSandbox()

    fake_app = object()
    monkeypatch.setattr(mbpp, "app", fake_app, raising=False)
    monkeypatch.setattr(mbpp, "image", FakeImage(), raising=False)
    monkeypatch.setattr(mbpp, "modal", SimpleNamespace(Sandbox=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr(mbpp.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(mbpp.subprocess, "check_output", lambda *a, **k: "deadbeef\n")

    out = tmp_path / "run-a-out"
    mbpp._entrypoint(str(out))
    assert captured["built_app"] is fake_app
    assert captured["kwargs"]["image"] is built
    assert built.object_id in captured["args"]
    assert captured["waited"] and captured["terminated"]
    assert (out / "mbpp_sandbox_evidence.json").is_file()


def test_h200_attaches_artifact_volume_with_block_network():
    sdk = Mock()
    image = sdk.Image.from_registry.return_value
    for method in (image.entrypoint, image.run_commands, image.add_local_file, image.env):
        method.return_value = image
    h200._define_app(sdk)
    sdk.Volume.from_name.assert_called_once_with(h200.ARTIFACT_VOLUME_NAME, create_if_missing=True)
    fn_kwargs = sdk.App.return_value.function.call_args.kwargs
    assert fn_kwargs["block_network"] is True
    assert fn_kwargs["volumes"] == {str(h200.ARTIFACT_MOUNT): sdk.Volume.from_name.return_value}


def test_h200_commits_manifest_to_volume_and_verifies_on_download(tmp_path, monkeypatch):
    mount = tmp_path / "vol"
    committed = []

    class FakeVolume:
        def commit(self):
            committed.append(True)

        def read_file(self, relpath):
            yield (mount / relpath).read_bytes()

    vol = FakeVolume()
    monkeypatch.setattr(h200, "ARTIFACT_MOUNT", mount)
    monkeypatch.setattr(h200, "artifact_volume", vol)
    monkeypatch.setattr(h200, "_tokenizer_pins", lambda *a, **k: None)
    validate_smoke = Mock()
    monkeypatch.setattr(h200, "validate_pre_sft_smoke", validate_smoke)
    monkeypatch.setattr(h200.subprocess, "check_output", lambda *a, **k: "NVIDIA H200\n")
    monkeypatch.setattr(h200.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))

    def fake_parity(work):
        (work.parent / "vllm_adapter.log").write_text("adapter ok\n", encoding="utf-8")
        (work.parent / "vllm_merged.log").write_text("merged ok\n", encoding="utf-8")
        return {"parity_mode": "pre_sft"}

    def fake_worker(python, stage, output, results):
        assert stage == "dev"
        results.mkdir(parents=True, exist_ok=True)
        for name in ("run.json", "responses.jsonl", "scores.jsonl", "summary.json"):
            (results / name).write_text("{}\n", encoding="utf-8")
        output.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(h200, "_parity", fake_parity)
    monkeypatch.setattr(h200, "_run_worker", fake_worker)

    receipt = h200._gpu("deadbeef1234", "run-test-1")
    assert committed == [True]
    assert receipt == {
        "run_id": "run-test-1",
        "revision": "deadbeef1234",
        "manifest_relpath": f"runs/run-test-1/{h200.ARTIFACT_MANIFEST}",
    }
    manifest = json.loads((mount / receipt["manifest_relpath"]).read_text(encoding="utf-8"))
    assert set(manifest["files"]) == h200.ARTIFACTS - {"gate1b_failure.json"}

    monkeypatch.setattr(h200, "run_h200", SimpleNamespace(remote=lambda rev, rid: receipt), raising=False)
    monkeypatch.setattr(h200.subprocess, "check_output", lambda *a, **k: "deadbeef1234\n")
    out = tmp_path / "downloaded"
    h200._entrypoint(str(out))
    assert validate_smoke.call_args_list == [call({"parity_mode": "pre_sft", "launcher_revision": "deadbeef1234"})] * 2
    assert {p.name for p in out.iterdir()} == h200.ARTIFACTS - {"gate1b_failure.json"}

    (mount / "runs/run-test-1/summary.json").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        h200._entrypoint(str(tmp_path / "downloaded-bad"))
