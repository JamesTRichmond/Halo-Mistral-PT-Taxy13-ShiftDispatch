"""Test launcher boundaries and evidence contracts without contacting Modal."""

import hashlib
import inspect
import json
from types import SimpleNamespace

import pytest

from competition.infra import modal_h200_gate1b as h200
from competition.infra import modal_mbpp_probe as mbpp


def test_cli_accepts_only_the_requested_output_parameter():
    for launcher in (mbpp, h200):
        (parameter,) = inspect.signature(launcher._entrypoint).parameters.values()
        assert parameter.name == "output_dir"
        assert parameter.annotation is str
        assert parameter.default is inspect.Parameter.empty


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


def test_failed_boundary_never_executes_reference_code(reference_file, monkeypatch):
    monkeypatch.setattr(mbpp, "_check_boundaries", lambda: (_ for _ in ()).throw(RuntimeError("cgroup not visible")))
    monkeypatch.setattr(mbpp, "_invoke", lambda _: pytest.fail("reference launched without controls"))
    evidence = mbpp._run_probe("im-fixture", "revision")
    assert evidence["reference_solutions_passed"] == {"tested": 0, "passed": 0}
    assert "cgroup not visible" in evidence["error"]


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
