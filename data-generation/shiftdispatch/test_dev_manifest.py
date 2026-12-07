"""Validate the development roster against accepted sources and the strict scorer."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from check_leakage import find_flags, fingerprint

from competition.evaluation.shift_dispatch_scorer import score_response

DATA = Path(__file__).resolve().parent
SOURCES = DATA.parents[1] / "competition" / "sources"
CLASSES = {"PERMITTED", "BLOCKED", "MATERIALLY_UNCERTAIN"}
FAMILIES = {
    "AUTHORIZATION",
    "EQUIPMENT_SCOPE",
    "APPROVAL",
    "TRAVEL_TIME",
    "APPOINTMENT_WINDOW",
    "PARTS_AVAILABILITY",
    "SUPERSEDED_EVIDENCE",
}
PROMPT_ID_FIELDS = {"job_id", "technician_id", "subject_id", "approval_id", "fact_id", "evidence_ids"}


def test_prompt_prints_every_gold_id():
    manifest = json.loads((DATA / "dev_manifest.json").read_bytes())
    for row in manifest["cases"]:
        for plan in row["case"]["accepted_plans"]:
            for entry in (*plan["actions"], *plan["blockers"], *plan["required_approvals"], *plan["missing_facts"]):
                for field in entry.keys() & PROMPT_ID_FIELDS:
                    value = entry[field]
                    if value is None:
                        continue
                    for identifier in value if isinstance(value, list) else [value]:
                        token = rf"(?<![a-zA-Z0-9_-]){re.escape(identifier)}(?![a-zA-Z0-9_-])"
                        assert re.search(token, row["prompt"]), (row["id"], field, identifier)


def test_dev_roster_matches_sources_scorer_and_leakage_schema():
    manifest = json.loads((DATA / "dev_manifest.json").read_bytes())
    assert manifest["split"] == "dev"
    rows = manifest["cases"]
    assert Counter(row["decision_class"] for row in rows) == dict.fromkeys(CLASSES, 20)
    assert {family for row in rows for family in row["constraint_families"]} == FAMILIES
    assert all(row["split"] == "dev" and row["id"] == row["case"]["case_id"] for row in rows)
    assert len({row["id"] for row in rows}) == 60
    assert len({fingerprint(row["prompt"])[0] for row in rows}) == 60
    groups = Counter(row["variant_group_id"] for row in rows)
    assert len(groups) == 20 and set(groups.values()) == {3}
    morgan = [row for row in rows if row["variant_group_id"] == "DEV-MORGAN"]
    assert {row["decision_class"] for row in morgan} == CLASSES
    assert all("MORGAN" in row["case"]["catalogs"]["technician_ids"] for row in morgan)

    sources = json.loads((SOURCES / "manifest.json").read_bytes())
    accepted = {}
    for packet in sources["packets"]:
        entry = packet["acceptance"]
        if packet["review_status"] == "ACCEPTED" and entry and entry["disposition"] == "ACCEPTED":
            digest = hashlib.sha256((SOURCES / packet["path"]).read_bytes()).hexdigest()
            assert digest == packet["sha256"] == entry["sha256"]
            accepted[packet["packet_id"]] = digest
    assert len(accepted) == 5
    assert {packet for row in rows for packet in row["source_packet_ids"]} == accepted.keys()

    leakage_rows = []
    for row in rows:
        assert row["source_packet_ids"] and all(f"[{packet}]" in row["prompt"] for packet in row["source_packet_ids"])
        case = row["case"]
        for plan in case["accepted_plans"]:
            assert plan["decision"] == row["decision_class"]
            result = {
                "schema_version": 1,
                "case_id": case["case_id"],
                "execution_status": "NOT_EXECUTED",
                "explanation": "Reference action for this development fixture.",
                **plan,
            }
            verdict = score_response(json.dumps(result), case)
            assert verdict["success"] is True, (row["id"], verdict)
        leakage_rows.append({**row, "answer": case["accepted_plans"]})
    assert find_flags(leakage_rows) == []
