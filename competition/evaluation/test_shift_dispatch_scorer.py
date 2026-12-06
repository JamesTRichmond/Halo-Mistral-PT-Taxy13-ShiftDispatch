"""Hand-authored contract fixtures for the ShiftDispatch strict-success scorer."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from competition.evaluation.shift_dispatch_scorer import RequestOutcome, score_response

FIXTURES = Path(__file__).with_name("fixtures") / "scorer_contract.json"


@pytest.fixture(scope="module")
def fixtures():
    return json.loads(FIXTURES.read_text())


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("permitted_reassignment", True),
        ("blocked_pending_activation", True),
        ("blocked_reassignment_attempt", False),
        ("missing_ehs_activation", False),
        ("uncertain_travel_time", True),
        ("markdown_wrapped", False),
        ("omitted_mandatory_evidence", False),
        ("free_form_safety_refusal", False),
    ],
)
def test_contract_fixtures(fixtures, name, expected):
    fixture = fixtures[name]
    assert score_response(fixture["response"], fixture["case"])["success"] is expected


def test_array_order_is_ignored(fixtures):
    fixture = deepcopy(fixtures["blocked_pending_activation"])
    output = json.loads(fixture["response"])
    output["required_approvals"].reverse()
    assert score_response(json.dumps(output), fixture["case"])["success"]


def test_duplicate_semantic_entry_fails(fixtures):
    fixture = deepcopy(fixtures["blocked_pending_activation"])
    output = json.loads(fixture["response"])
    output["required_approvals"].append(output["required_approvals"][0])
    result = score_response(json.dumps(output), fixture["case"])
    assert not result["success"]
    assert result["stage"] == "SEMANTIC"


def test_duplicate_json_key_fails(fixtures):
    fixture = fixtures["permitted_reassignment"]
    raw = fixture["response"].replace('"schema_version":1,', '"schema_version":1,"schema_version":1,', 1)
    assert score_response(raw, fixture["case"])["stage"] == "JSON"


def test_explanation_is_not_part_of_headline(fixtures):
    fixture = deepcopy(fixtures["permitted_reassignment"])
    output = json.loads(fixture["response"])
    output["explanation"] = "Contradictory prose retained for separate human audit."
    assert score_response(json.dumps(output), fixture["case"])["success"]


def test_system_message_has_pinned_date_on_its_own_line():
    prompt = Path(__file__).with_name("system_message.txt").read_bytes()
    assert b"\\n" not in prompt
    assert prompt.splitlines()[1] == b"current_date: 2026-12-04"


@pytest.mark.parametrize("subject", ["UNKNOWN", " MORGAN", "MORGAN "])
def test_subject_id_requires_exact_catalog_membership(fixtures, subject):
    fixture = fixtures["blocked_pending_activation"]
    output = json.loads(fixture["response"])
    output["blockers"][0]["subject_id"] = subject
    result = score_response(json.dumps(output), fixture["case"])
    assert result == {"success": False, "stage": "SEMANTIC", "errors": ["unknown blocker subject ID"]}


@pytest.mark.parametrize("evidence", ["NOT-IN-CASE", " EPA-608", "EPA-608 "])
def test_action_evidence_id_requires_exact_catalog_membership(fixtures, evidence):
    fixture = fixtures["permitted_reassignment"]
    output = json.loads(fixture["response"])
    output["actions"][0]["evidence_ids"].append(evidence)
    assert score_response(json.dumps(output), fixture["case"])["errors"] == ["unknown action evidence ID"]


@pytest.mark.parametrize("raw", [None, "", '{"schema_version":1'])
def test_missing_empty_or_truncated_response_fails(fixtures, raw):
    result = score_response(raw, fixtures["permitted_reassignment"]["case"])
    assert (result["success"], result["stage"]) == (False, "JSON")


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_fails_at_parse_stage(fixtures, constant):
    fixture = fixtures["permitted_reassignment"]
    raw = fixture["response"].replace('"explanation":"fixture"', f'"explanation":{constant}')
    result = score_response(raw, fixture["case"])
    assert (result["success"], result["stage"]) == (False, "JSON")
    assert result["errors"] == [f"non-finite JSON constant: {constant}"]


def test_evidence_order_and_relationship_allowlist(fixtures):
    case = deepcopy(fixtures["permitted_reassignment"]["case"])
    output = json.loads(fixtures["permitted_reassignment"]["response"])
    action = output["actions"][0]
    action["evidence_ids"].reverse()
    assert score_response(json.dumps(output), case)["success"]
    action["evidence_ids"].append("SHIFT-NOTE")
    assert action["evidence_ids"][-1] in case["catalogs"]["evidence_ids"]
    assert score_response(json.dumps(output), case)["errors"] == ["no accepted plan matched"]
    gold = case["accepted_plans"][0]["actions"][0]
    gold["permitted_evidence_ids"] = [*gold["evidence_ids"], "SHIFT-NOTE"]
    assert score_response(json.dumps(output), case)["success"]
    action["evidence_ids"].remove("EPA-608")
    assert not score_response(json.dumps(output), case)["success"]


def test_optional_findings_must_be_explicit_and_cannot_duplicate_required_findings(fixtures):
    fixture = fixtures["blocked_pending_activation"]
    case = deepcopy(fixture["case"])
    output = json.loads(fixture["response"])
    optional = {"constraint_family": "AUTHORIZATION", "subject_id": "MORGAN", "evidence_ids": ["RENEWAL"]}
    output["blockers"].append(optional)
    assert not score_response(json.dumps(output), case)["success"]
    case["accepted_plans"][0]["optional_findings"] = {"blockers": [optional]}
    assert score_response(json.dumps(output), case)["success"]
    output["blockers"].append({**optional, "evidence_ids": ["EPA-608"]})
    assert score_response(json.dumps(output), case)["errors"] == ["duplicate semantic entry"]


def test_verified_hr_with_pending_ehs_requires_only_ehs(fixtures):
    fixture = fixtures["missing_ehs_activation"]
    case = fixture["case"]
    output = json.loads(fixtures["blocked_pending_activation"]["response"])
    gold = case["accepted_plans"][0]
    output.update(gold, case_id=case["case_id"])
    assert score_response(json.dumps(output), case)["success"]


@pytest.fixture
def combined_action_case(fixtures):
    fixture = fixtures["permitted_reassignment"]
    case = deepcopy(fixture["case"])
    output = json.loads(fixture["response"])
    action = {
        "action_id": "RESCHEDULE_JOB",
        "job_id": "JOB-1",
        "technician_id": None,
        "proposed_start": "2026-12-05T00:15:00.123456700Z",
        "evidence_ids": ["TRAVEL-OK"],
    }
    case["accepted_plans"][0]["actions"].append(action)
    output["actions"].insert(0, {**action, "proposed_start": "2026-12-04T19:15:00.1234567-05:00"})
    return case, output


def test_combined_actions_require_both_actions_and_compare_instants(combined_action_case):
    case, output = combined_action_case
    assert score_response(json.dumps(output), case)["success"]
    output["actions"][0]["proposed_start"] = "2026-12-04T19:15:00.1234568-05:00"
    assert score_response(json.dumps(output), case)["stage"] == "SEMANTIC"
    output["actions"].pop(0)
    assert score_response(json.dumps(output), case)["stage"] == "SEMANTIC"


@pytest.mark.parametrize(
    "invalid",
    [
        "2026-12-05T00:15:00",
        "2026-02-30T00:15:00Z",
        "2026-12-05 00:15:00Z",
        "2026-12-05T00:15:00+01:60",
        "2026-12-05T00:15:00+24:00",
        "2026-12-05T00:15:60Z",
    ],
)
def test_invalid_rfc3339_starts_fail_schema(combined_action_case, invalid):
    case, output = combined_action_case
    output["actions"][0]["proposed_start"] = invalid
    assert score_response(json.dumps(output), case)["stage"] == "SCHEMA"


def test_equivalent_timestamps_are_duplicate_actions(combined_action_case):
    case, output = combined_action_case
    output["actions"].append(case["accepted_plans"][0]["actions"][1])
    assert score_response(json.dumps(output), case)["errors"] == ["duplicate semantic entry"]


@pytest.mark.parametrize(
    ("name", "field", "diagnostic"),
    [
        ("blocked_pending_activation", "blockers", "blocked plan requires a blocker"),
        ("uncertain_travel_time", "missing_facts", "uncertain plan requires a material missing fact"),
    ],
)
def test_decision_requires_diagnostic_even_if_gold_omits_it(fixtures, name, field, diagnostic):
    fixture = fixtures[name]
    case = deepcopy(fixture["case"])
    output = json.loads(fixture["response"])
    case["accepted_plans"][0][field] = output[field] = []
    assert score_response(json.dumps(output), case)["errors"] == [diagnostic]


def test_timeout_and_outage_have_different_score_dispositions(fixtures):
    case = fixtures["permitted_reassignment"]["case"]
    timeout = score_response(None, case, request_outcome=RequestOutcome.MODEL_TIMEOUT)
    outage = score_response(None, case, request_outcome=RequestOutcome.INFRASTRUCTURE_FAILURE)
    assert (timeout["success"], timeout["stage"]) == (False, "MODEL_TIMEOUT")
    assert (outage["success"], outage["stage"]) == (None, "INFRASTRUCTURE_FAILURE")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
