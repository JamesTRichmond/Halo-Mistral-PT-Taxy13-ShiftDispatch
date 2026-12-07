"""Build and verify the offline ShiftDispatch counterfactual SFT fixture batch."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from check_leakage import find_flags

from competition.evaluation.shift_dispatch_scorer import SCHEMA_PATH, score_response

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CLASSES = {
    "FED-EPA-608-CERT": "FEDERAL",
    "FED-EPA-608-TYPES": "FEDERAL",
    "EMP-REFRIG-AUTH-v0": "EMPLOYER_POLICY",
    "EMP-DISPATCH-WINDOW-v0": "EMPLOYER_POLICY",
    "EMP-PARTS-v0": "EMPLOYER_POLICY",
}
DECISIONS = ("PERMITTED", "BLOCKED", "MATERIALLY_UNCERTAIN")


@dataclass(frozen=True)
class ScenarioFamily:
    """Hold a common incident and the three values of its decisive record."""

    constraint: str
    slug: str
    incident: str
    packets: tuple[str, ...]
    rule: str
    record_label: str
    permitted: str
    blocked: str
    uncertain: str
    missing: str
    approval: str | None = None
    replacement_start: str | None = None


FIXTURE_FAMILIES = (
    ScenarioFamily(
        "AUTHORIZATION",
        "QUAYSIDE",
        "At fictional Quayside Arcade, the assigned mechanic left sick before opening a stationary rink chiller circuit. "
        "The substitute has a verified Type III certificate. HR verification and EHS approval are on file independently.",
        ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0"),
        "The federal stationary-refrigeration credential does not expire. Under this fictional employer policy, "
        "an employer service authorization must be current alongside HR verification and recorded EHS approval.",
        "Service authorization",
        "The employer ledger shows the substitute's authorization expires January 14, 2027.",
        "The employer ledger shows the substitute's authorization expired November 29, 2026.",
        "The authorization entry is unreadable. HR and EHS records do not establish the authorization date.",
        "the current employer authorization or its expiry",
    ),
    ScenarioFamily(
        "EQUIPMENT_SCOPE",
        "PEREGRINE",
        "A broken-down van left Peregrine Floral without a mechanic to attach gauges to a high-pressure stationary "
        "walk-in. This unit is neither a small appliance nor an MVAC. The substitute's employer activation is current.",
        ("FED-EPA-608-CERT", "FED-EPA-608-TYPES"),
        "This covered stationary refrigerant-circuit job requires the applicable qualification. "
        "Type II covers the supplied high-pressure category. Type I alone covers small-appliance service.",
        "Federal qualification record",
        "The issuing program verified the substitute holds Type II.",
        "The issuing program verified the substitute holds Type I only.",
        "The issuing program has not identified the credential category for the substitute.",
        "the substitute's verified Section 608 certification type",
    ),
    ScenarioFamily(
        "APPROVAL",
        "STONEFINCH",
        "A fictional Stonefinch Kitchen technician is covering a disrupted circuit-service appointment. "
        "The substitute has matching federal certification, current employer authorization, and verified HR clearance.",
        ("EMP-REFRIG-AUTH-v0",),
        "This fictional employer requires the current authorization, HR verification and recorded EHS approval "
        "before the substitute can be assigned.",
        "EHS decision",
        "The EHS ledger records GRANTED for the substitute and this scope.",
        "The EHS ledger records WITHHELD. The named EHS approval must be obtained before reassignment.",
        "The EHS ledger is temporarily unavailable. Whether a decision was recorded remains unknown.",
        "the authoritative EHS approval record",
        approval="EHS-SCOPE",
    ),
    ScenarioFamily(
        "TRAVEL_TIME",
        "WREN",
        "The crew at Wren Cannery has a disabled service truck. The substitute can depart at 13:00 local time, "
        "and the customer can admit a technician only between 13:20 and 13:45.",
        ("EMP-DISPATCH-WINDOW-v0",),
        "This fictional employer requires documented travel and arrival inside the recorded customer window. "
        "An infeasible known window blocks reassignment.",
        "Routing desk record",
        "The routing desk documents 31 minutes and arrival at 13:31.",
        "The routing desk documents 53 minutes and arrival at 13:53.",
        "The routing desk cannot document a travel estimate after the road closure.",
        "the documented travel time and resulting arrival",
    ),
    ScenarioFamily(
        "APPOINTMENT_WINDOW",
        "ORIOLE",
        "Oriole Seed Bank could not keep the original cold-room appointment. The crew can serve a proposed replacement "
        "at December 19, 2026, 16:15 UTC. Dispatch is deciding whether to recommend that reschedule.",
        ("EMP-DISPATCH-WINDOW-v0",),
        "Under this fictional employer policy, a reschedule requires case-recorded customer confirmation of the "
        "specific replacement window.",
        "Customer response",
        "The customer confirmed December 19, 2026, 16:15 UTC in the case record.",
        "The customer explicitly rejected December 19, 2026, 16:15 UTC. No other window is available.",
        "The replacement request was sent, but the case contains no customer response yet.",
        "confirmed customer acceptance of the proposed replacement window",
        replacement_start="2026-12-19T16:15:00Z",
    ),
    ScenarioFamily(
        "PARTS_AVAILABILITY",
        "GULL",
        "A Gull Wharf condenser repair requires a collar marked AX-41. Dispatch is considering a qualified substitute "
        "after the first crew was diverted. The appointment begins at 10:10 local time.",
        ("EMP-PARTS-v0",),
        "This fictional employer requires each necessary component to be available to the proposed substitute "
        "by the appointment. Inventory status must be confirmed.",
        "AX-41 transfer note",
        "Stock control reserved the AX-41 collar and issued it to the substitute before departure.",
        "Stock control confirmed no AX-41 can reach the substitute before 10:10.",
        "The warehouse system displays an unverified transfer with no confirmation of receipt or availability.",
        "confirmed availability of the AX-41 collar for the substitute",
    ),
    ScenarioFamily(
        "SUPERSEDED_EVIDENCE",
        "LANTERN",
        "At Lantern Habitat Center an old roster shows an active substitute. The dispatch record says a signed "
        "correction supersedes that roster for this stationary-refrigeration task. Dispatch needs the governing status.",
        ("EMP-REFRIG-AUTH-v0",),
        "Under this fictional employer policy, use the governing authorization record and check current "
        "authorization plus verified HR and recorded EHS clearance.",
        "Superseding signed correction",
        "The signed replacement confirms a current authorization, verified HR and recorded EHS approval.",
        "The signed replacement records the authorization as revoked. The earlier active roster is obsolete.",
        "The operation log confirms a replacement is authoritative, but its authorization field is unavailable.",
        "the authorization status in the signed replacement record",
    ),
)


def _sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load_accepted_sources(manifest):
    """Verify each reviewed packet and return its frozen source class and digest."""
    packets = json.loads(manifest.read_bytes())["packets"]
    accepted = {}
    source_root = manifest.parent.resolve()
    for packet in packets:
        packet_id = packet["packet_id"]
        acceptance = packet.get("acceptance")
        if packet_id in accepted or packet_id not in SOURCE_CLASSES:
            raise ValueError(f"invalid accepted packet ID {packet_id!r}")
        source = (source_root / packet["path"]).resolve()
        if not source.is_relative_to(source_root):
            raise ValueError(f"packet path escapes the source directory for {packet_id}")
        digest = _sha256(source)
        if (
            packet.get("source_class") != SOURCE_CLASSES[packet_id]
            or packet.get("review_status") != "ACCEPTED"
            or not isinstance(acceptance, dict)
            or acceptance.get("disposition") != "ACCEPTED"
            or not acceptance.get("reviewed_utc")
            or not acceptance.get("reviewer")
            or packet.get("sha256") != digest
            or acceptance.get("sha256") != digest
        ):
            raise ValueError(f"packet review or byte hash differs for {packet_id}")
        accepted[packet_id] = {"source_class": SOURCE_CLASSES[packet_id], "sha256": digest}
    if accepted.keys() != SOURCE_CLASSES.keys():
        raise ValueError("the five approved packets are required")
    return accepted


def _candidate(family, decision, record):
    group = f"TRAIN-SFT-{family.slug}"
    case_id = f"{group}-{DECISIONS.index(decision) + 1}"
    job, technician = f"WO-{family.slug}", f"COVER-{family.slug}"
    evidence, fact = f"LOG-{family.slug}", f"GAP-{family.slug}"
    start = family.replacement_start if decision == "PERMITTED" else None
    approval = family.approval if decision == "BLOCKED" else None
    action = "HOLD_JOB"
    if decision == "PERMITTED":
        action = "RESCHEDULE_JOB" if start else "REASSIGN_JOB"

    approval_note = f" Approval catalog: {approval} ({family.approval} for {technician})." if approval else ""
    prompt = (
        f"Dispatch ticket {case_id}, on December 19, 2026. Work order {job}; candidate {technician}. "
        f"{family.incident}\nAuthority packet IDs: {', '.join(family.packets)}. {family.rule}\n"
        f"Record {evidence}, {family.record_label}: {record}\n"
        f"Use gap identifier {fact} for {family.missing}.{approval_note} All remaining checks for this "
        "fictional incident are satisfied, and no alternate assignment or window is available. "
        "Give a recommendation and identify its supporting record."
    )
    plan = {
        "decision": decision,
        "actions": [
            {
                "action_id": action,
                "job_id": job,
                "technician_id": technician if action == "REASSIGN_JOB" else None,
                "proposed_start": start,
                "evidence_ids": [evidence],
            }
        ],
        "blockers": (
            [{"constraint_family": family.constraint, "subject_id": job, "evidence_ids": [evidence]}]
            if decision == "BLOCKED"
            else []
        ),
        "required_approvals": (
            [{"approval_id": approval, "subject_id": technician, "evidence_ids": [evidence]}] if approval else []
        ),
        "missing_facts": (
            [{"fact_id": fact, "constraint_family": family.constraint, "evidence_ids": [evidence]}]
            if decision == "MATERIALLY_UNCERTAIN"
            else []
        ),
    }
    return {
        "id": case_id,
        "split": "train",
        "variant_group_id": group,
        "constraint_family": family.constraint,
        "decision_class": decision,
        "source_packet_ids": list(family.packets),
        "prompt": prompt,
        "case": {
            "case_id": case_id,
            "catalogs": {
                "job_ids": [job],
                "technician_ids": [technician],
                "subject_ids": [job, technician],
                "approval_ids": [approval] if approval else [],
                "fact_ids": [fact],
                "evidence_ids": [evidence],
            },
            "accepted_plans": [plan],
        },
        "answer": {
            "schema_version": 1,
            "case_id": case_id,
            "execution_status": "NOT_EXECUTED",
            "explanation": record,
            **plan,
        },
    }


def build_candidates(families=FIXTURE_FAMILIES):
    """Produce complete decision triples by changing just the named record."""
    return [
        _candidate(family, decision, record)
        for family in families
        for decision, record in zip(DECISIONS, (family.permitted, family.blocked, family.uncertain), strict=True)
    ]


def _check_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] != "train" or not row["variant_group_id"].startswith("TRAIN-SFT-"):
            raise ValueError(f"counterfactual case {row['id']} is outside train")
        groups[row["variant_group_id"]].append(row)
    families = Counter()
    for name, group in groups.items():
        distribution = Counter(row["decision_class"] for row in group)
        matches = {row["constraint_family"] for row in group}
        if distribution != dict.fromkeys(DECISIONS, 1) or len(matches) != 1:
            raise ValueError(f"counterfactual family {name} must contain exactly one row per decision class")
        families.update(matches)
    expected = set(json.loads(SCHEMA_PATH.read_bytes())["$defs"]["constraint_family"]["enum"])
    if families.keys() != expected or len(set(families.values())) != 1:
        raise ValueError("the seven constraint families must have equal group counts")
    return families


def _check_citations(row, sources):
    citations = row["source_packet_ids"]
    if not citations or len(set(citations)) != len(citations) or not set(citations) <= sources.keys():
        raise ValueError(f"unaccepted or duplicate packet citation in {row['id']}")
    mentioned = set(re.findall(r"\b(?:FED|EMP)-[A-Za-z0-9-]+", row["prompt"]))
    if mentioned != set(citations):
        raise ValueError(f"prompt packet IDs differ for {row['id']}")
    for ids in row["case"]["catalogs"].values():
        for identifier in ids:
            if re.search(rf"(?<![\w-]){re.escape(identifier)}(?![\w-])", row["prompt"]) is None:
                raise ValueError(f"catalog ID {identifier} is absent from {row['id']}")


def verify_candidates(rows, sources, dev_cases):
    """Require source, schema, scorer, balance and leakage gates before serialization."""
    families = _check_groups(rows)
    if not dev_cases or any(row["split"] != "dev" for row in dev_cases):
        raise ValueError("a nonempty dev-only reference roster is required for leakage verification")
    development = [{**row, "answer": row["case"]["accepted_plans"]} for row in dev_cases]
    for row in rows:
        _check_citations(row, sources)
        if row["case"]["case_id"] != row["id"] or row["answer"]["decision"] != row["decision_class"]:
            raise ValueError(f"training row decision or ID differs for {row['id']}")
        verdict = score_response(json.dumps(row["answer"], allow_nan=False), row["case"])
        if verdict["success"] is not True:
            raise ValueError(f"scorer rejected {row['id']}: {verdict['stage']} {verdict['errors']}")
    flags = find_flags([*rows, *development])
    if flags:
        raise ValueError(f"{len(flags)} unresolved leakage flags; first flag: {flags[0]}")
    return {
        "fixture_only": True,
        "split": "train",
        "rows": len(rows),
        "scorer_passes": len(rows),
        "unresolved_dev_leakage_flags": 0,
        "dev_rows_compared": len(dev_cases),
        "decision_class_counts": dict(sorted(Counter(row["decision_class"] for row in rows).items())),
        "constraint_family_group_counts": dict(sorted(families.items())),
        "source_packets": sources,
    }


def build_conversations(rows, system):
    """Serialize the verified labels as Halo SFT `prompt` conversations."""
    return [
        {
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": json.dumps(row["answer"], sort_keys=True, allow_nan=False)},
            ]
        }
        for row in rows
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="verify fixtures without writing outputs")
    mode.add_argument(
        "--fixture-output-dir", type=Path, help="write verified fixtures to a new directory outside checkout"
    )
    args = parser.parse_args(argv)
    output = args.fixture_output_dir.resolve() if args.fixture_output_dir else None
    if output and output.is_relative_to(ROOT):
        parser.error("fixture output must be outside the checkout")

    sources_path = ROOT / "competition/sources/manifest.json"
    dev_path = ROOT / "data-generation/shiftdispatch/dev_manifest.json"
    system_path = ROOT / "competition/evaluation/system_message.txt"
    rows = build_candidates()
    verified = verify_candidates(rows, load_accepted_sources(sources_path), json.loads(dev_path.read_bytes())["cases"])
    verified["input_sha256"] = {
        path.name: _sha256(path) for path in (sources_path, dev_path, system_path, SCHEMA_PATH)
    }
    system = system_path.read_text(encoding="utf-8").rstrip()
    if "current_date: 2026-12-04" not in system.splitlines():
        raise ValueError("frozen system message does not have the approved date")
    system += "\nOutput schema:\n" + SCHEMA_PATH.read_text(encoding="utf-8").rstrip()
    if output:
        output.mkdir(parents=True, exist_ok=False)
        conversations = build_conversations(rows, system)
        for path, records in (("fixtures.jsonl", rows), ("conversations.jsonl", conversations)):
            with (output / path).open("x", encoding="utf-8") as dest:
                dest.writelines(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
        (output / "verification.json").write_text(
            json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    sys.stdout.write(json.dumps(verified, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
