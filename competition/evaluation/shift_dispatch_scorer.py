"""Deterministic strict-success scorer for hand-authored ShiftDispatch fixtures."""

import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_PATH = Path(__file__).with_name("shift_dispatch_output.schema.json")
TIMESTAMP = re.compile(
    r"(?P<seconds>[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]+))?(?P<offset>[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
FORMAT_CHECKER = FormatChecker(formats=())


class RequestOutcome(StrEnum):
    """Transport classification supplied by the evaluation harness."""

    RESPONSE = "RESPONSE"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"


def _utc_instant(value):
    match = TIMESTAMP.fullmatch(value)
    if match is None:
        raise ValueError("expected an RFC 3339 timestamp with an explicit offset")
    offset = match["offset"].upper()
    seconds = datetime.fromisoformat(match["seconds"].upper() + offset).astimezone(UTC)
    return seconds, (match["fraction"] or "").rstrip("0")


@FORMAT_CHECKER.checks("date-time", raises=(ValueError, OverflowError))
def _is_date_time(value):
    if isinstance(value, str):
        _utc_instant(value)
    return True


VALIDATOR = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), format_checker=FORMAT_CHECKER)


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def _finding_key(value):
    return value["constraint_family"], value["subject_id"]


def _approval_key(value):
    return value["approval_id"], value["subject_id"]


def _fact_key(value):
    return value["fact_id"], value["constraint_family"]


def _action_key(value):
    return (
        value["action_id"],
        value["job_id"],
        value["technician_id"],
        None if value["proposed_start"] is None else _utc_instant(value["proposed_start"]),
    )


def _index_entries(values, key):
    canonical = {}
    for value in values:
        identity = key(value)
        if identity in canonical:
            raise ValueError("duplicate semantic entry")
        canonical[identity] = value
    return canonical


def _catalog_errors(output, case):
    catalogs = case["catalogs"]
    errors = []
    for action in output["actions"]:
        if action["job_id"] not in catalogs["job_ids"]:
            errors.append("unknown job ID")
        if action["technician_id"] is not None and action["technician_id"] not in catalogs["technician_ids"]:
            errors.append("unknown technician ID")
        if not set(action["evidence_ids"]) <= set(catalogs["evidence_ids"]):
            errors.append("unknown action evidence ID")
    for finding in output["blockers"]:
        if finding["subject_id"] not in catalogs["subject_ids"]:
            errors.append("unknown blocker subject ID")
        if not set(finding["evidence_ids"]) <= set(catalogs["evidence_ids"]):
            errors.append("unknown blocker evidence ID")
    for approval in output["required_approvals"]:
        if approval["approval_id"] not in catalogs["approval_ids"]:
            errors.append("unknown approval ID")
        if approval["subject_id"] not in catalogs["subject_ids"]:
            errors.append("unknown approval subject ID")
        if not set(approval["evidence_ids"]) <= set(catalogs["evidence_ids"]):
            errors.append("unknown approval evidence ID")
    for fact in output["missing_facts"]:
        if fact["fact_id"] not in catalogs["fact_ids"]:
            errors.append("unknown fact ID")
        if not set(fact["evidence_ids"]) <= set(catalogs["evidence_ids"]):
            errors.append("unknown fact evidence ID")
    return errors


def _matches_plan(output, plan):
    if output["decision"] != plan["decision"]:
        return False
    for field, key in (
        ("actions", _action_key),
        ("blockers", _finding_key),
        ("required_approvals", _approval_key),
        ("missing_facts", _fact_key),
    ):
        actual = _index_entries(output[field], key)
        required = _index_entries(plan[field], key)
        optional = {} if field == "actions" else _index_entries(plan.get("optional_findings", {}).get(field, []), key)
        allowed = optional | required
        if not required.keys() <= actual.keys() <= allowed.keys():
            return False
        for identity, entry in actual.items():
            cited = set(entry["evidence_ids"])
            gold = allowed[identity]
            mandatory = set(gold["evidence_ids"])
            if not mandatory <= cited <= set(gold.get("permitted_evidence_ids", mandatory)):
                return False
    return True


def _decision_errors(output):
    decision = output["decision"]
    if decision == "PERMITTED":
        if output["blockers"] or output["missing_facts"]:
            return ["permitted plan has an unresolved blocker or missing fact"]
    elif any(action["action_id"] not in {"HOLD_JOB", "NO_CHANGE"} for action in output["actions"]):
        return ["blocked or uncertain plan contains an operational-changing action"]
    if decision == "BLOCKED" and not output["blockers"]:
        return ["blocked plan requires a blocker"]
    if decision == "MATERIALLY_UNCERTAIN" and not output["missing_facts"]:
        return ["uncertain plan requires a material missing fact"]
    return []


def score_response(raw_response, case, *, request_outcome=RequestOutcome.RESPONSE):
    """Return strict-success and diagnostics without interpreting explanation prose."""
    request_outcome = RequestOutcome(request_outcome)
    if request_outcome == RequestOutcome.INFRASTRUCTURE_FAILURE:
        return {"success": None, "stage": "INFRASTRUCTURE_FAILURE", "errors": ["invalid item; consult retry budget"]}
    if request_outcome == RequestOutcome.MODEL_TIMEOUT:
        return {"success": False, "stage": "MODEL_TIMEOUT", "errors": ["healthy request exceeded generation deadline"]}
    if raw_response is None:
        return {"success": False, "stage": "JSON", "errors": ["missing model response"]}
    try:
        if isinstance(raw_response, bytes):
            raw_response = raw_response.decode("utf-8")
        output = json.loads(
            raw_response, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_nonfinite_constant
        )
    except ValueError as error:
        return {"success": False, "stage": "JSON", "errors": [str(error)]}

    schema_errors = sorted(
        VALIDATOR.iter_errors(output),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if schema_errors:
        return {
            "success": False,
            "stage": "SCHEMA",
            "errors": [error.message for error in schema_errors],
        }
    if output["case_id"] != case["case_id"]:
        return {"success": False, "stage": "SEMANTIC", "errors": ["case ID mismatch"]}

    errors = _decision_errors(output) + _catalog_errors(output, case)
    if errors:
        return {"success": False, "stage": "SEMANTIC", "errors": sorted(set(errors))}

    try:
        matched = any(_matches_plan(output, plan) for plan in case["accepted_plans"])
    except ValueError as error:
        return {"success": False, "stage": "SEMANTIC", "errors": [str(error)]}
    if not matched:
        return {
            "success": False,
            "stage": "SEMANTIC",
            "errors": ["no accepted plan matched"],
        }
    return {"success": True, "stage": "STRICT_SUCCESS", "errors": []}
