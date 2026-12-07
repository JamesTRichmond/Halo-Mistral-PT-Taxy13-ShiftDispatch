"""Deterministic scorers for the five ShiftDispatch general regression categories."""

import ast
import hashlib
import importlib
import json
import os
import random
import re
import signal
import string
import subprocess
import sys
import threading
from contextlib import suppress
from copy import deepcopy
from datetime import date
from decimal import Decimal
from pathlib import Path

from competition.infra.validate_mbpp_sandbox import validate as validate_mbpp_evidence

CATEGORIES = (
    "reading",
    "arithmetic",
    "instruction_following",
    "structured_extraction",
    "basic_coding",
)
ASCII_EDGE = " \t\n\r\v\f"
DECIMAL = r"[+-]?[0-9]+(?:\.[0-9]+)?"
FINAL = re.compile(rf"FINAL: ({DECIMAL})")
ARTICLES = re.compile(r"\b(?:a|an|the)\b")
REMOVE_PUNCTUATION = str.maketrans("", "", string.punctuation)
PYTHON_CELL = re.compile(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", re.DOTALL)
SHA256 = re.compile(r"[0-9a-f]{64}")
_IFEVAL_LOCK = threading.Lock()


class ScoringInfrastructureError(RuntimeError):
    """A trusted scoring backend failed before producing a valid verdict."""


def _reading_normalize(value):
    text = ARTICLES.sub(" ", value.lower().translate(REMOVE_PUNCTUATION))
    return " ".join(text.split())


def _reading(raw_response, gold):
    answers = gold["answers"]
    if not isinstance(answers, list) or any(not isinstance(answer, str) for answer in answers):
        raise ValueError("reading answers must be a list of strings")
    if not raw_response.strip():
        return False
    prediction = "" if raw_response.strip(ASCII_EDGE) == "ABSTAIN" else _reading_normalize(raw_response)
    aliases = {_reading_normalize(answer) for answer in answers} - {""}
    return prediction in (aliases or {""})


def _arithmetic(raw_response, gold):
    answer = gold["answer"]
    if not isinstance(answer, str) or not re.fullmatch(DECIMAL, answer):
        raise ValueError("arithmetic gold must be a signed decimal string")
    lines = raw_response.splitlines()
    if not lines or sum(line.lstrip(ASCII_EDGE).startswith("FINAL:") for line in lines) != 1:
        return False
    final = FINAL.fullmatch(lines[-1])
    return final is not None and Decimal(final[1]) == Decimal(answer)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def _read_json(source):
    return json.loads(source, object_pairs_hook=_unique_object, parse_constant=_reject_nonfinite, parse_float=Decimal)


def _same_json(actual, expected):
    if isinstance(expected, float):
        expected = Decimal(str(expected))
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_json(a, b) for a, b in zip(actual, expected, strict=True))
    if isinstance(expected, Decimal):
        return expected.is_finite() and actual.is_finite() and actual == expected
    return actual == expected


def _structured_extraction(raw_response, gold):
    expected = gold["object"]
    date_fields = gold.get("date_fields", [])
    if not isinstance(expected, dict) or not isinstance(date_fields, list):
        raise ValueError("extraction gold must declare an object and optional list of date fields")
    for field in date_fields:
        if not isinstance(field, str) or field not in expected:
            raise ValueError("extraction date fields must name existing keys")
        value = expected[field]
        if value is not None and (not isinstance(value, str) or date.fromisoformat(value).isoformat() != value):
            raise ValueError("extraction gold dates must use YYYY-MM-DD or null")
    try:
        actual = _read_json(raw_response)
    except (ValueError, RecursionError):
        return False
    return _same_json(actual, expected)


def _extract_python(raw_response):
    candidate = raw_response.strip(ASCII_EDGE)
    if candidate.startswith("\x60\x60\x60"):
        cell = PYTHON_CELL.fullmatch(candidate)
        if cell is None:
            return None
        candidate = cell[1]
    try:
        parsed = ast.parse(candidate)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return candidate if parsed.body else None


def _check_ifeval_row(row):
    gold = row["gold"]
    identifiers, kwargs = gold["instruction_id_list"], gold["kwargs"]
    if not isinstance(row["prompt"], str) or not row["prompt"].strip():
        raise ValueError("IFEval must provide the original prompt")
    if (
        not isinstance(identifiers, list)
        or not identifiers
        or any(not isinstance(identifier, str) or not identifier for identifier in identifiers)
        or not isinstance(kwargs, list)
        or len(kwargs) != len(identifiers)
        or any(not isinstance(options, dict) for options in kwargs)
    ):
        raise ValueError("IFEval must supply nonempty instruction IDs and one kwargs object per instruction")


def _check_mbpp_row(row):
    gold = row["gold"]
    imports, tests = gold["test_imports"], gold["test_list"]
    if (
        not isinstance(imports, list)
        or any(not isinstance(value, str) for value in imports)
        or not isinstance(tests, list)
        or not tests
        or any(not isinstance(value, str) or not value.strip() for value in tests)
    ):
        raise ValueError("MBPP must supply an imports list and at least one nonempty test")


def _binary_verdict(result):
    if type(result) is not bool:
        raise ScoringInfrastructureError("scoring runner must return a Boolean verdict")
    return result


def score_case(category, row, raw_response, *, coding_runner=None, ifeval_runner=None):
    """Return one binary score, raising if trusted gold or runner evidence is invalid."""
    if not isinstance(raw_response, str):
        raise TypeError("raw_response must be a string")
    if category == "reading":
        return _reading(raw_response, row["gold"])
    if category == "arithmetic":
        return _arithmetic(raw_response, row["gold"])
    if category == "structured_extraction":
        return _structured_extraction(raw_response, row["gold"])
    if category == "instruction_following":
        _check_ifeval_row(row)
        if ifeval_runner is None:
            raise ScoringInfrastructureError("official offline IFEval runner is required")
        return bool(raw_response.strip()) and _binary_verdict(ifeval_runner(row, raw_response))
    if category == "basic_coding":
        _check_mbpp_row(row)
        if coding_runner is None:
            raise ScoringInfrastructureError("validated MBPP sandbox runner is required")
        code = _extract_python(raw_response)
        return code is not None and _binary_verdict(coding_runner(row, code))
    raise ValueError(f"unknown general regression category: {category}")


def make_ifeval_runner(path):
    """Load the strict scorer from a trusted, previously pinned local Google IFEval checkout."""
    root = Path(path).resolve(strict=True)
    package = root if root.name == "instruction_following_eval" else root / "instruction_following_eval"
    if not package.is_dir():
        raise ScoringInfrastructureError("local instruction_following_eval directory is missing")
    stem = "evaluation_lib" if (package / "evaluation_lib.py").is_file() else "evaluation_main"
    expected = package / f"{stem}.py"
    if not expected.is_file():
        raise ScoringInfrastructureError("strict IFEval scorer source is missing")
    with _IFEVAL_LOCK:
        sys.path.insert(0, str(package.parent))
        try:
            official = importlib.import_module(f"instruction_following_eval.{stem}")
        finally:
            sys.path.pop(0)
        if Path(official.__file__).resolve() != expected.resolve():
            raise ScoringInfrastructureError("loaded IFEval scorer differs from the pinned checkout")
    if not callable(getattr(official, "test_instruction_following_strict", None)) or not callable(
        getattr(official, "InputExample", None)
    ):
        raise ScoringInfrastructureError("pinned IFEval checkout lacks its strict API")

    def run(row, raw_response):
        gold = row["gold"]
        prompt = row["prompt"]
        example = official.InputExample(
            key=gold.get("key", 0),
            prompt=prompt,
            instruction_id_list=list(gold["instruction_id_list"]),
            kwargs=deepcopy(gold["kwargs"]),
        )
        with _IFEVAL_LOCK:
            state = random.getstate()
            detector = getattr(sys.modules.get("langdetect"), "DetectorFactory", None)
            detector_seed = detector.seed if detector is not None else None
            random.seed(0)
            if detector is not None:
                detector.seed = 0
            try:
                result = official.test_instruction_following_strict(example, {prompt: raw_response})
            finally:
                random.setstate(state)
                if detector is not None:
                    detector.seed = detector_seed
        return _binary_verdict(result.follow_all_instructions)

    return run


def _run_mbpp_process(path, request):
    with subprocess.Popen(
        [str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=path.parent,
        env={"PATH": os.environ.get("PATH", os.defpath), "LANG": "C.UTF-8", "TZ": "UTC"},
        start_new_session=True,
        text=True,
        encoding="utf-8",
    ) as process:
        try:
            stdout, _ = process.communicate(json.dumps(request), timeout=15)
        except subprocess.TimeoutExpired as error:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise ScoringInfrastructureError(
                "MBPP sandbox runner did not return before its transport deadline"
            ) from error
        if process.returncode != 0:
            raise ScoringInfrastructureError(f"MBPP sandbox runner exited with status {process.returncode}")
    try:
        value = _read_json(stdout)
    except (ValueError, RecursionError) as error:
        raise ScoringInfrastructureError("MBPP sandbox runner returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ScoringInfrastructureError("MBPP sandbox runner returned a non-object verdict")
    return value


def make_mbpp_runner(runner_path, evidence_path):
    """Bind a trusted per-attempt MBPP sandbox executor to its owner-verified preflight evidence."""
    path = Path(runner_path).resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ScoringInfrastructureError("MBPP sandbox runner must be an executable file")
    evidence = _read_json(Path(evidence_path).read_text(encoding="utf-8"))
    validate_mbpp_evidence(evidence)
    manifest_hash = evidence.get("reference_manifest_sha256")
    with path.open("rb") as runner:
        runner_hash = hashlib.file_digest(runner, "sha256").hexdigest()
    if not isinstance(manifest_hash, str) or not SHA256.fullmatch(manifest_hash):
        raise ScoringInfrastructureError("MBPP reference manifest hash is invalid")
    if evidence.get("runner_sha256") != runner_hash:
        raise ScoringInfrastructureError("MBPP preflight must attest the SHA-256 of the per-attempt runner")

    def run(row, code):
        gold = row["gold"]
        tests = len(gold["test_list"])
        result = _run_mbpp_process(
            path,
            {
                "schema_version": 1,
                "candidate_code": code,
                "test_imports": gold["test_imports"],
                "test_list": gold["test_list"],
                "reference_manifest_sha256": manifest_hash,
                "limits": {
                    "network": False,
                    "cpu": 1,
                    "memory_mib": 1024,
                    "pids": 32,
                    "scratch_mib": 64,
                    "wall_seconds": 10,
                },
            },
        )
        if result.get("sandbox_destroyed") is not True or result.get("reference_manifest_sha256") != manifest_hash:
            raise ScoringInfrastructureError("MBPP runner did not prove sandbox teardown and manifest identity")
        status = result.get("status")
        if status == "passed":
            if type(result.get("tests_passed")) is not int or result["tests_passed"] != tests:
                raise ScoringInfrastructureError("MBPP passed verdict does not cover every supplied test")
            return True
        if status in ("test_failed", "candidate_error", "candidate_timeout"):
            return False
        raise ScoringInfrastructureError("MBPP sandbox runner reported an infrastructure or unknown failure")

    return run
