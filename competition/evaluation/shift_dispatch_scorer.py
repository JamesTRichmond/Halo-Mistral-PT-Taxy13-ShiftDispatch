"""Deterministic strict-success scorer for hand-authored ShiftDispatch fixtures."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).with_name("shift_dispatch_output.schema.json")


class DuplicateKeyError(ValueError):
    """Raised when a JSON object repeats a key."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(key)
        result[key] = value
    return result


def _finding_key(value):
    return (
        value["constraint_family"],
        value["subject_id"],
        frozenset(value["evidence_ids"]),
    )


def _approval_key(value):
    return (
        value["approval_id"],
        value["subject_id"],
        frozenset(value["evidence_ids"]),
    )


def _fact_key(value):
    return (
        value["fact_id"],
        value["constraint_family"],
        frozenset(value["evidence_ids"]),
    )


def _action_key(value):
    return (
        value["action_id"],
        value["job_id"],
        value["technician_id"],
        value["proposed_start"],
        frozenset(value["evidence_ids"]),
    )


def _as_set(values, key):
    canonical = [key(value) for value in values]
    if len(canonical) != len(set(canonical)):
        raise ValueError("duplicate semantic entry")
    return set(canonical)


def _catalog_errors(output, case):
    catalogs = case["catalogs"]
    errors = []
    for action in output["actions"]:
        if action["job_id"] not in catalogs["job_ids"]:
            errors.append("unknown job ID")
        if (
            action["technician_id"] is not None
            and action["technician_id"] not in catalogs["technician_ids"]
        ):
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
    return (
        output["decision"] == plan["decision"]
        and _as_set(output["actions"], _action_key)
        == _as_set(plan["actions"], _action_key)
        and _as_set(output["blockers"], _finding_key)
        == _as_set(plan["blockers"], _finding_key)
        and _as_set(output["required_approvals"], _approval_key)
        == _as_set(plan["required_approvals"], _approval_key)
        and _as_set(output["missing_facts"], _fact_key)
        == _as_set(plan["missing_facts"], _fact_key)
    )


def score_response(raw_response, case):
    """Return strict-success and diagnostics without interpreting explanation prose."""
    try:
        output = json.loads(raw_response, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, DuplicateKeyError) as error:
        return {"success": False, "stage": "JSON", "errors": [str(error)]}

    schema_errors = sorted(
        Draft202012Validator(json.loads(SCHEMA_PATH.read_text())).iter_errors(output),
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

    errors = _catalog_errors(output, case)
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
