"""Run the frozen sanitized MBPP references inside a bounded Modal sandbox."""

import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from competition.infra.validate_mbpp_sandbox import REQUIRED_TRUE, validate

_resolved = Path(__file__).resolve()
ROOT = _resolved.parents[2] if len(_resolved.parents) > 2 else _resolved.parent
SNAPSHOT = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
REFERENCES = Path("/opt/mbpp/references.json")
REMOTE_SCRIPT = "/opt/shift/competition/infra/modal_mbpp_probe.py"
SCRATCH_BYTES = 64 * 1024**2
WALL_SECONDS = 10
REFERENCE_COUNT = 427
SANDBOX_CPU = (1.0, 1.0)
SANDBOX_MEMORY = (1024, 1024)
SANDBOX_RUNTIME = "vm"
SANDBOX_UID = 65534
SANDBOX_GID = 65534
SANDBOX_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp"}
_LIMITS = """
import resource
for name, limit in (
    (resource.RLIMIT_NPROC, 32),
    (resource.RLIMIT_FSIZE, 64 * 1024**2),
    (resource.RLIMIT_NOFILE, 64),
    (resource.RLIMIT_CORE, 0),
):
    resource.setrlimit(name, (limit, limit))
"""


def _build_references():
    from datasets import load_dataset  # noqa: PLC0415

    splits = load_dataset("google-research-datasets/mbpp", "sanitized", revision=SNAPSHOT, token=False)
    rows = [
        {
            "task_id": row["task_id"],
            "code": row["code"],
            "imports": row["test_imports"],
            "tests": row["test_list"],
        }
        for split in sorted(splits)
        for row in splits[split]
    ]
    if len(rows) != REFERENCE_COUNT or len({row["task_id"] for row in rows}) != REFERENCE_COUNT:
        raise ValueError("expected 427 distinct sanitized task IDs")
    if any(not row["code"].strip() or not row["tests"] for row in rows):
        raise ValueError("sanitized reference source or assertions are missing")
    raw = (json.dumps(sorted(rows, key=lambda row: row["task_id"]), sort_keys=True) + "\n").encode()
    REFERENCES.parent.mkdir(parents=True, exist_ok=True)
    REFERENCES.write_bytes(raw)
    REFERENCES.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="utf-8")


def _reference_source(row):
    imports = row["imports"]
    if isinstance(imports, str):
        imports = [imports]
    if not row["tests"] or not row["code"].strip():
        raise ValueError("reference task has no code or tests")
    segments = (("imports", "\n".join(imports)), ("reference", row["code"]), ("assertions", "\n".join(row["tests"])))
    return "\n".join(
        f"exec(compile({code!r}, {name!r}, 'exec', dont_inherit=True), globals())" for name, code in segments
    )


def _sandbox_command():
    command = [
        "bwrap",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--disable-userns",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--uid",
        str(SANDBOX_UID),
        "--gid",
        str(SANDBOX_GID),
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind-try",
        "/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        str(SCRATCH_BYTES),
        "--perms",
        "01777",
        "--tmpfs",
        "/tmp",
        "--remount-ro",
        "/",
        "--remount-ro",
        "/dev",
        "--remount-ro",
        "/proc",
        "--chdir",
        "/tmp",
    ]
    for key, value in SANDBOX_ENV.items():
        command.extend(("--setenv", key, value))
    return [*command, "--", "/usr/local/bin/python", "-B", "-"]


def _marker_pids(marker):
    found = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError, PermissionError):
            if any(arg == marker.encode() for arg in path.read_bytes().split(b"\0")):
                found.append(path.parent.name)
    return found


def _invoke(source, marker=None):
    start = monotonic()
    observed = set()
    stop = threading.Event()

    def observe():
        while not stop.is_set():
            observed.update(_marker_pids(marker))
            stop.wait(0.1)

    watcher = threading.Thread(target=observe, daemon=True) if marker else None
    if watcher:
        watcher.start()
    with subprocess.Popen(
        _sandbox_command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/",
        user=SANDBOX_UID,
        group=SANDBOX_GID,
        extra_groups=[],
        start_new_session=True,
        text=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(_LIMITS + "\n" + source, timeout=WALL_SECONDS)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=2)
            status = "timeout"
        else:
            status = "pass" if process.returncode == 0 else f"exit:{process.returncode}"
        finally:
            stop.set()
            if watcher:
                watcher.join()
    return status, stdout, stderr, monotonic() - start, sorted(observed)


_PROCESS_LIMIT_PROBE = r"""
def verify_process_identity(enforced, diagnostics, uid_map):
    uid = diagnostics["real_uid"]
    outer_uid = None
    for line in uid_map.splitlines():
        inner, outer, count = map(int, line.split())
        if inner <= uid < inner + count:
            outer_uid = outer + uid - inner
            break
    diagnostics.update(uid_map=uid_map, outer_uid=outer_uid)
    return enforced and uid != 0 and outer_uid == uid


def probe_process_limit():
    configured = resource.getrlimit(resource.RLIMIT_NPROC)
    children = []
    spawn_errno = None
    reader, writer = os.pipe()
    try:
        for _ in range(33):
            # Keep every child alive until the parent closes the shared write end.
            children.append(subprocess.Popen([sys.executable, "-c", "import os; os.read(0, 1)"], stdin=reader))
    except OSError as error:
        spawn_errno = error.errno
    finally:
        live = sum(child.poll() is None for child in children)
        os.close(writer)
        os.close(reader)
        for child in children:
            child.wait()
    # The probing parent also counts toward a ceiling of 32.
    enforced = spawn_errno == errno.EAGAIN and 25 <= live == len(children) <= 31
    return enforced, {
        "rlimit_nproc": list(configured),
        "children_started": len(children),
        "children_live": live,
        "spawn_errno": spawn_errno,
        "real_uid": os.getuid(),
    }
"""


_BOUNDARIES = (
    r"""
import errno
import json
import os
import resource
import socket
import subprocess
import sys

def verified_denial(path):
    try:
        with open(path, "xb"):
            pass
    except OSError as error:
        return error.errno in (errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOENT)
    return False

try:
    with socket.create_connection(("1.1.1.1", 443), timeout=0.6):
        network_denied = False
except OSError:
    network_denied = True

outside_write_denied = all(
    verified_denial(path) for path in ("/isolation-probe", "/usr/isolation-probe", "/dev/shm/isolation-probe")
)
root_read_only = bool(os.statvfs("/").f_flag & os.ST_RDONLY)
scratch = os.statvfs("/tmp")
scratch_limit = scratch.f_frsize * scratch.f_blocks
clean = not os.listdir("/tmp")
with open("/tmp/freshness-marker", "w") as handle:
    handle.write("this must never survive another invocation")

with open("/tmp/file-limit", "wb") as handle:
    try:
        os.ftruncate(handle.fileno(), 64 * 1024**2 + 1)
    except OSError as error:
        file_limit = error.errno == errno.EFBIG
    else:
        file_limit = False

fds = []
try:
    for _ in range(65):
        fds.append(os.open("/dev/null", os.O_RDONLY))
except OSError as error:
    fd_limit = error.errno == errno.EMFILE
else:
    fd_limit = False
finally:
    for fd in fds:
        os.close(fd)

"""
    + _PROCESS_LIMIT_PROBE
    + r"""
pid_limit, process_limit_diagnostics = probe_process_limit()
with open("/proc/self/uid_map") as handle:
    pid_limit = verify_process_identity(pid_limit, process_limit_diagnostics, handle.read().strip())
with open("/proc/self/status") as handle:
    process_limit_diagnostics["cap_effective"] = next(
        line.split()[1] for line in handle if line.startswith("CapEff:")
    )

with open("/proc/self/mountinfo") as handle:
    mountpoints = [line.split()[4] for line in handle]
host_mounts_absent = all(
    target == "/" or target.startswith(("/usr", "/lib", "/bin", "/dev", "/proc", "/tmp"))
    for target in mountpoints
) and not any(os.path.exists(path) for path in ("/workspace", "/opt/shift", "/opt/mbpp", "/home"))
print(json.dumps({
    "network_denied": network_denied,
    "outside_write_denied": outside_write_denied,
    "secrets_absent": set(os.environ) <= {"PATH", "HOME", "TMPDIR", "PWD", "LC_CTYPE"},
    "file_size_limit_enforced": file_limit and scratch_limit == 64 * 1024**2,
    "open_file_limit_enforced": fd_limit,
    "process_limit_enforced": pid_limit,
    "process_limit_diagnostics": process_limit_diagnostics,
    "clean_task_directory": clean,
    "mount_isolation": {
        "host_mounts_absent": host_mounts_absent,
        "root_read_only": root_read_only,
        "scratch_isolated_per_task": clean and scratch_limit == 64 * 1024**2,
    },
}))
"""
)


def _cgroup_value(name):
    root = Path("/sys/fs/cgroup")
    groups = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next((line.split(":", 2)[2].lstrip("/") for line in groups if line.startswith("0::")), "")
    for directory in dict.fromkeys((root / relative, root)):
        path = directory / name
        if path.is_file():
            return path.read_text().strip()
    return ""


def _vm_memtotal_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return 0


def _check_boundaries():
    cpu = _cgroup_value("cpu.max").split()
    memory = _cgroup_value("memory.max")
    cpu_ok = len(cpu) == 2 and cpu[0].isdigit() and cpu[1].isdigit() and int(cpu[0]) == int(cpu[1]) > 0
    memory_ok = memory == str(SCRATCH_BYTES * 16)
    if (not cpu_ok or not memory_ok) and SANDBOX_RUNTIME == "vm":
        vcpus = os.cpu_count()
        mem_kib = _vm_memtotal_kib()
        if vcpus == int(SANDBOX_CPU[1]):
            cpu_ok = True
            cpu = [f"vm:{vcpus}"]
        if 900 * 1024 <= mem_kib <= SANDBOX_MEMORY[1] * 1024:
            memory_ok = True
            memory = f"vm:{mem_kib}kB"
    if not cpu_ok or not memory_ok:
        raise RuntimeError(f"exact cgroup CPU or memory limit not visible: cpu={cpu!r}, memory={memory!r}")
    controls = []
    for _ in ("base", "trained"):
        status, stdout, stderr, _, _ = _invoke(_BOUNDARIES)
        if status != "pass":
            raise RuntimeError(f"sandbox boundary preflight failed ({status}): {stderr[-1000:]}")
        controls.append(json.loads(stdout))
    marker = "mbpp-cleanup-" + uuid.uuid4().hex
    child = "import time; print('descendant-ready', flush=True); time.sleep(60)"
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}, {marker!r}], start_new_session=True)\n"
        "time.sleep(60)\n"
    )
    status, stdout, _, elapsed, observed = _invoke(code, marker)
    remaining = _marker_pids(marker)
    return {
        **controls[0],
        "cpu_limit_enforced": cpu_ok,
        "memory_limit_enforced": memory_ok,
        "wall_time_enforced": status == "timeout" and WALL_SECONDS <= elapsed <= WALL_SECONDS + 2.5,
        "descendants_killed": bool(observed) and "descendant-ready" in stdout and not remaining,
        "symmetric_base_trained": controls[0] == controls[1],
        "cpu_max": cpu,
        "memory_max": memory,
        "pids_max": _cgroup_value("pids.max"),
        "timeout_probe_seconds": elapsed,
        "timeout_observed_descendant_count": len(observed),
    }


def _run_probe(image_id, revision):
    evidence = {
        "image_digest": image_id,
        "image_digest_kind": "modal_immutable_image_id",
        "sandbox_runtime": SANDBOX_RUNTIME,
        "launcher_revision": revision,
        "captured_utc": datetime.now(UTC).isoformat(),
        "dataset_revision": SNAPSHOT,
        "reference_solutions_passed": {"tested": 0, "passed": 0},
    }
    try:
        raw = REFERENCES.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != REFERENCES.with_suffix(".sha256").read_text():
            raise ValueError("image-baked reference manifest hash changed")
        evidence["reference_manifest_sha256"] = digest
        evidence.update(_check_boundaries())
        if not all(evidence.get(key) is True for key in REQUIRED_TRUE) or not all(
            evidence["mount_isolation"].values()
        ):
            raise RuntimeError("one or more sandbox boundaries failed")
        rows = json.loads(raw)
        if len(rows) != REFERENCE_COUNT or len({row["task_id"] for row in rows}) != REFERENCE_COUNT:
            raise ValueError("reference roster size differs from acceptance contract")
        results = []
        failures = Counter()
        for row in rows:
            status, _, error, elapsed, _ = _invoke(_reference_source(row))
            results.append({"task_id": row["task_id"], "status": status, "elapsed_seconds": elapsed})
            if status != "pass":
                root = status, error.strip().splitlines()[-1] if error.strip() else ""
                failures[root] += 1
                if failures[root] >= 2:
                    break
        evidence["reference_results"] = results
        evidence["reference_solutions_passed"] = {
            "tested": len(results),
            "passed": sum(row["status"] == "pass" for row in results),
        }
        validate(evidence)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        evidence["error"] = str(error)
    return evidence


def _output_path(value):
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("output directory must be outside the checkout")
    return path


def _entrypoint(output_dir: str):
    output = _output_path(output_dir)
    inputs = ["competition/infra/modal_mbpp_probe.py", "competition/infra/validate_mbpp_sandbox.py"]
    subprocess.run(["git", "ls-files", "--error-unmatch", *inputs], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *inputs], cwd=ROOT, check=False).returncode != 0:
        raise ValueError("commit changes to the Run A launch inputs before launching")
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    built = image.build(app)
    sandbox = modal.Sandbox.create(
        "python",
        "-m",
        "competition.infra.modal_mbpp_probe",
        built.object_id,
        revision,
        app=app,
        image=built,
        cpu=SANDBOX_CPU,
        memory=SANDBOX_MEMORY,
        runtime=SANDBOX_RUNTIME,
        block_network=True,
        timeout=7200,
        workdir="/opt/shift",
        env={"PYTHONPATH": "/opt/shift"},
        secrets=[],
        volumes={},
    )
    try:
        raw = sandbox.stdout.read()
        stderr = sandbox.stderr.read()
        sandbox.wait()
    finally:
        sandbox.terminate()
    if not raw.strip():
        raise RuntimeError(f"Run A sandbox produced no JSON output: {stderr[-2000:]}")
    evidence = json.loads(raw)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "mbpp_sandbox_evidence.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if "error" in evidence:
        raise RuntimeError(f"Run A did not pass; see {path}: {evidence['error']}")
    validate(evidence)
    sys.stdout.write(f"MBPP_SANDBOX_EVIDENCE_VALID: {path}\n")


def _define_app(sdk):
    application = sdk.App("shiftdispatch-mbpp-probe")
    container = (
        sdk.Image.debian_slim(python_version="3.12")
        .apt_install("bubblewrap")
        .pip_install("datasets==4.8.4", "pytest==9.0.2")
        .env({"PYTHONPATH": "/opt/shift"})
        .add_local_file(
            ROOT / "competition/infra/validate_mbpp_sandbox.py",
            "/opt/shift/competition/infra/validate_mbpp_sandbox.py",
            copy=True,
        )
        .run_function(_build_references)
        .add_local_file(
            ROOT / "competition/infra/modal_mbpp_probe.py",
            "/opt/shift/competition/infra/modal_mbpp_probe.py",
            copy=True,
        )
    )
    application.local_entrypoint()(_entrypoint)
    return application, container


try:
    import modal
except ModuleNotFoundError:
    modal = None

if modal is not None and __name__ != "__main__":
    app, image = _define_app(modal)

if __name__ == "__main__":
    sys.stdout.write(json.dumps(_run_probe(sys.argv[1], sys.argv[2])) + "\n")
