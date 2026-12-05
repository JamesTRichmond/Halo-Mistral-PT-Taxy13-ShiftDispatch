"""Hand-authored contract fixtures for the ShiftDispatch strict-success scorer."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from competition.evaluation.shift_dispatch_scorer import score_response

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
    raw = fixture["response"].replace(
        '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,', 1
    )
    assert score_response(raw, fixture["case"])["stage"] == "JSON"


def test_explanation_is_not_part_of_headline(fixtures):
    fixture = deepcopy(fixtures["permitted_reassignment"])
    output = json.loads(fixture["response"])
    output["explanation"] = "Contradictory prose retained for separate human audit."
    assert score_response(json.dumps(output), fixture["case"])["success"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
