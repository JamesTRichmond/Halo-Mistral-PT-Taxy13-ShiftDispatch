"""Offline scorer and scoring backend contract tests."""

import hashlib
import json
import random
from types import SimpleNamespace

import pytest

from competition.evaluation import general_regression_scorers as scoring
from competition.infra.validate_mbpp_sandbox import REQUIRED_TRUE


@pytest.mark.parametrize(
    ("response", "answers", "expected"),
    [
        ("The, NEW York.", ["Boston", "New York"], True),
        ("\tABSTAIN\r\n", [], True),
        ("ABSTAIN", ["Boston"], False),
        ("abstain", [], False),
        ("ABSTAIN.", [], False),
        ("\u00a0ABSTAIN\u00a0", [], False),
        ("", [], False),
        (" \t\n", [], False),
        ("Caf\u00e9", ["Cafe"], False),
        ("The River", ["river", "a"], True),
    ],
)
def test_reading_normalized_exact_match(response, answers, expected):
    assert scoring.score_case("reading", {"gold": {"answers": answers}}, response) is expected


@pytest.mark.parametrize(
    ("response", "answer", "expected"),
    [
        ("Work up to the answer.\nFINAL: +007.500\n", "7.5", True),
        ("FINAL: -0.00", "0", True),
        ("FINAL: 9007199254740993", "9007199254740992", False),
        ("FINAL: 7.5\nFINAL: 7.5", "7.5", False),
        ("  FINAL: 7.5\nFINAL: 7.5", "7.5", False),
        ("FINAL: 7.5\ntherefore yes", "7.5", False),
        ("FINAL: 7.5\n\n", "7.5", False),
        ("FINAL: 7.5 ", "7.5", False),
        ("FINAL: 75e-1", "7.5", False),
        ("FINAL: .5", "0.5", False),
        ("FINAL: null", "0", False),
        ("final: 7.5", "7.5", False),
        ("ABSTAIN", "0", False),
    ],
)
def test_arithmetic_requires_one_exact_last_line(response, answer, expected):
    assert scoring.score_case("arithmetic", {"gold": {"answer": answer}}, response) is expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.150}', True),
        (
            '{"invoice":{"paid":false,"cents":true},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15}',
            False,
        ),
        ('{"invoice":{"paid":0,"cents":1},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15}', False),
        ('{"invoice":{"paid":false,"cents":1.0},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15}', False),
        ('{"invoice":{"paid":false,"cents":1},"date":"20261205","hold":null,"tags":["A","B"],"rate":0.15}', False),
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05 ","hold":null,"tags":["A","B"],"rate":0.15}', False),
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","hold":"null","tags":["A","B"],"rate":0.15}', False),
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","tags":["A","B"],"rate":0.15}', False),
        (
            '{"invoice":{"paid":false,"cents":1,"extra":0},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15}',
            False,
        ),
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","hold":null,"tags":["B","A"],"rate":0.15}', False),
        (
            '{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15000000000000001}',
            False,
        ),
        ('{"invoice":{"paid":false,"cents":1},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":NaN}', False),
        (
            '{"invoice":{"paid":false,"cents":1,"cents":1},"date":"2026-12-05","hold":null,"tags":["A","B"],"rate":0.15}',
            False,
        ),
    ],
)
def test_extraction_uses_exact_json_and_canonical_dates(response, expected):
    gold = {
        "object": {
            "invoice": {"paid": False, "cents": 1},
            "date": "2026-12-05",
            "hold": None,
            "tags": ["A", "B"],
            "rate": 0.15,
        },
        "date_fields": ["date", "hold"],
    }
    assert scoring.score_case("structured_extraction", {"gold": gold}, response) is expected


def test_noncanonical_extraction_dates_fail_configuration():
    row = {"gold": {"object": {"date": "20261205"}, "date_fields": ["date"]}}
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        scoring.score_case("structured_extraction", row, '{"date":"20261205"}')


@pytest.fixture
def ifeval_row():
    return {
        "prompt": "Return JSON containing exactly one city.",
        "gold": {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]},
    }


def test_ifeval_dispatches_unmodified_response_and_requires_strict_runner(ifeval_row):
    raw = '{"city":"Boise"}\n'
    with pytest.raises(scoring.ScoringInfrastructureError, match="official offline"):
        scoring.score_case("instruction_following", ifeval_row, raw)
    seen = []

    def run(row, response):
        seen.append((row, response))
        return True

    assert scoring.score_case("instruction_following", ifeval_row, raw, ifeval_runner=run)
    assert not scoring.score_case("instruction_following", ifeval_row, " \n", ifeval_runner=run)
    assert seen == [(ifeval_row, raw)]


def test_ifeval_factory_selects_strict_entrypoint_and_restores_rng(tmp_path, monkeypatch, ifeval_row):
    package = tmp_path / "instruction_following_eval"
    package.mkdir()
    file = package / "evaluation_lib.py"
    file.touch()
    calls = []

    def strict(example, responses):
        calls.append((example, responses, random.random()))
        return SimpleNamespace(follow_all_instructions=responses[example.prompt] == "exact")

    scorer = SimpleNamespace(
        __file__=str(file), InputExample=SimpleNamespace, test_instruction_following_strict=strict
    )
    monkeypatch.setattr(scoring.importlib, "import_module", lambda name: scorer)
    before = random.getstate()
    runner = scoring.make_ifeval_runner(tmp_path)
    assert scoring.score_case("instruction_following", ifeval_row, "exact", ifeval_runner=runner)
    assert not scoring.score_case("instruction_following", ifeval_row, "not exact", ifeval_runner=runner)
    assert random.getstate() == before
    assert calls[0][0].prompt == ifeval_row["prompt"]
    assert calls[0][0].instruction_id_list == ifeval_row["gold"]["instruction_id_list"]
    assert calls[0][1] == {ifeval_row["prompt"]: "exact"}
    assert calls[0][2] == calls[1][2]


@pytest.fixture
def mbpp_row():
    return {"gold": {"test_imports": [], "test_list": ["assert f() == 4", "assert isinstance(f(), int)"]}}


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [
        ("def f():\n    return 4", "def f():\n    return 4"),
        ("\x60\x60\x60python\ndef f():\n    return 4\n\x60\x60\x60", "def f():\n    return 4"),
        ("\x60\x60\x60javascript\ndef f():\n    return 4\n\x60\x60\x60", None),
        ("\x60\x60\x60python\nx = 1\n\x60\x60\x60\n\x60\x60\x60python\nx = 2\n\x60\x60\x60", None),
        ("I suggest:\n\x60\x60\x60python\nx = 1\n\x60\x60\x60", None),
        ("def f(:\n    return 4", None),
        ("# no code", None),
        ("", None),
    ],
)
def test_coding_parser_submits_one_python_solution_only(mbpp_row, raw, parsed):
    seen = []
    assert scoring.score_case(
        "basic_coding", mbpp_row, raw, coding_runner=lambda row, code: not seen.append(code)
    ) is (parsed is not None)
    assert seen == ([parsed] if parsed is not None else [])


@pytest.fixture
def validated_runner_paths(tmp_path):
    exe = tmp_path / "sandbox_runner"
    exe.write_bytes(b"approved executable artifact")
    exe.chmod(0o700)
    evidence_path = tmp_path / "evidence.json"
    evidence = {
        **dict.fromkeys(REQUIRED_TRUE, True),
        "image_digest": "immutable-image",
        "launcher_revision": "frozen-revision",
        "captured_utc": "2026-12-07T01:00:00Z",
        "mount_isolation": {
            "host_mounts_absent": True,
            "root_read_only": True,
            "scratch_isolated_per_task": True,
        },
        "reference_solutions_passed": {"tested": 427, "passed": 427},
        "reference_manifest_sha256": "a" * 64,
        "runner_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
    }
    evidence_path.write_text(json.dumps(evidence))
    return exe, evidence_path


def test_mbpp_factory_binds_approved_runner_and_sandbox_verdict(validated_runner_paths, mbpp_row, monkeypatch):
    seen = []

    def invoke(path, request):
        seen.append((path, request))
        return {
            "status": "passed",
            "tests_passed": 2,
            "sandbox_destroyed": True,
            "reference_manifest_sha256": "a" * 64,
        }

    monkeypatch.setattr(scoring, "_run_mbpp_process", invoke)
    runner = scoring.make_mbpp_runner(*validated_runner_paths)
    assert scoring.score_case("basic_coding", mbpp_row, "def f(): return 4", coding_runner=runner)
    assert seen[0][0] == validated_runner_paths[0]
    request = seen[0][1]
    assert request["candidate_code"] == "def f(): return 4"
    assert request["test_list"] == mbpp_row["gold"]["test_list"]
    assert request["limits"] == {
        "network": False,
        "cpu": 1,
        "memory_mib": 1024,
        "pids": 32,
        "scratch_mib": 64,
        "wall_seconds": 10,
    }


def test_mbpp_rejects_missing_runner_or_mismatched_evidence(validated_runner_paths, mbpp_row):
    with pytest.raises(scoring.ScoringInfrastructureError, match="validated MBPP"):
        scoring.score_case("basic_coding", mbpp_row, "def f(): return 4")
    exe, evidence_path = validated_runner_paths
    exe.write_bytes(b"different executable")
    with pytest.raises(scoring.ScoringInfrastructureError, match="SHA-256"):
        scoring.make_mbpp_runner(exe, evidence_path)


@pytest.mark.parametrize(
    ("status", "destroyed", "passed", "result"),
    [
        ("test_failed", True, 1, False),
        ("candidate_timeout", True, 0, False),
        ("passed", True, 1, "every supplied test"),
        ("passed", False, 2, "sandbox teardown"),
        ("infrastructure_failure", True, 0, "unknown failure"),
    ],
)
def test_mbpp_distinguishes_candidate_failure_from_invalid_evidence(
    validated_runner_paths, mbpp_row, monkeypatch, status, destroyed, passed, result
):
    response = {
        "status": status,
        "tests_passed": passed,
        "sandbox_destroyed": destroyed,
        "reference_manifest_sha256": "a" * 64,
    }
    monkeypatch.setattr(scoring, "_run_mbpp_process", lambda path, request: response)
    runner = scoring.make_mbpp_runner(*validated_runner_paths)
    if isinstance(result, str):
        with pytest.raises(scoring.ScoringInfrastructureError, match=result):
            scoring.score_case("basic_coding", mbpp_row, "def f(): return 4", coding_runner=runner)
    else:
        assert scoring.score_case("basic_coding", mbpp_row, "def f(): return 4", coding_runner=runner) is result
