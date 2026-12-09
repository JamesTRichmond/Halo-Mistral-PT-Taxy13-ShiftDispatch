"""Build and verify a disjoint 240-case ShiftDispatch held-out manifest (split: sealed_run1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(Path(__file__).resolve().parent), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from build_sft_fixtures import (  # noqa: E402
    DECISIONS,
    ScenarioFamily,
    _approvals_tuple,
    _blocker_target,
    _canonical_explanation,
    _format_prompt,
    build_training_corpus,
    canonical_system_message,
    load_accepted_sources,
)
from check_leakage import find_flags  # noqa: E402
from competition.evaluation.shift_dispatch_scorer import score_response  # noqa: E402

FAMILIES_80 = (
    # 8 constraint families x 3 decisions x 10 incidents = 240 singleton cases (80 per decision class).
    # Note: 8 families x 10 incidents = 80 per decision class across PERMITTED, BLOCKED, MATERIALLY_UNCERTAIN.
)


def _eval_families() -> tuple[ScenarioFamily, ...]:
    # 10 families x 8 incidents per decision class = 80 per class x 3 classes = 240 cases.
    # Keep 24 families x 10 incidents/class? Wait: 240 / 3 = 80 per class.
    # 8 constraint families -> 10 incidents per family per class = 80 per class = 240 total.
    specs = [
        (
            "AUTHORIZATION",
            "HARBORLINE",
            "At Harborline Cold Storage, the scheduled lead left before servicing a blast-freezer skid. "
            "A backup mechanic holds a valid Type II certificate with independent HR and EHS sign-offs.",
            ("FED-EPA-608-CERT", "FED-EPA-608-TYPES", "EMP-REFRIG-AUTH-v0"),
            "Federal Section 608 credentials do not expire; fictional employer policy requires a current service "
            "authorization alongside HR verification and recorded EHS approval.",
            "Service authorization",
            "Employer authorization ledger lists active status through March 15, 2027.",
            "Employer authorization ledger shows authorization lapsed November 18, 2026.",
            "Authorization record is illegible and lacks any effective or expiration entry.",
            "current service authorization status",
        ),
        (
            "EQUIPMENT_SCOPE",
            "IRONWORKS",
            "At Ironworks Brewery, a low-pressure centrifugal chiller needs service after an afternoon trip. "
            "The standby tech has active HR and EHS records on file.",
            ("FED-EPA-608-CERT", "FED-EPA-608-TYPES", "EMP-REFRIG-AUTH-v0"),
            "Type III covers low-pressure stationary chillers whereas Type I covers small appliances; "
            "fictional employer policy requires current authorization, HR verification, and EHS approval.",
            "Credential and equipment scope",
            "Technician holds a verified EPA Type III certification with active employer authorization.",
            "Technician holds only an EPA Type I certification, which does not cover low-pressure chillers.",
            "Certification tier entry is omitted from the dispatched technician record.",
            "EPA certification appliance category",
        ),
        (
            "APPROVAL",
            "COPPERFIELD",
            "At Copperfield Grocers, a glycol rack loop needs pre-weekend inspection after a schedule shift. "
            "Federal certification and employer authorization are current.",
            ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0"),
            "Fictional employer policy requires current authorization, verified HR status, and recorded EHS "
            "approval before assigning stationary refrigerant work.",
            "EHS approval record",
            "Docket records explicit EHS approval and verified HR status for the assignment.",
            "Docket records an explicit EHS hold denying clearance for this assignment.",
            "EHS approval ledger entry is missing from the handoff packet.",
            "EHS approval status",
            None,
            None,
            "technician",
            "bracketed",
            "Handover note mentions a pending safety review.",
        ),
        (
            "TRAVEL_TIME",
            "MILLBROOK",
            "At Millbrook Cannery, an emergency walk-in cooler call opens for a 14:00-15:00 arrival slot. "
            "The candidate technician has verified federal credentials and active employer authorization.",
            ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0", "EMP-DISPATCH-WINDOW-v0"),
            "Fictional employer policy requires documented travel arriving inside the customer window for "
            "reassignment, and customer confirmation for any replacement time.",
            "Route travel telemetry",
            "Dispatch log documents 32 minutes transit from current site, arriving at 14:22 inside 14:00-15:00.",
            "Dispatch log documents 95 minutes transit from current site, arriving at 15:25 past 15:00.",
            "Dispatch log lacks a recorded travel duration or departure timestamp.",
            "documented transit time and arrival estimate",
        ),
        (
            "APPOINTMENT_WINDOW",
            "REDWOOD",
            "At Redwood Dairy Depot, a condenser fan call cannot be met in its original 09:00-10:00 window. "
            "The technician holds verified credentials and active authorization.",
            ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0", "EMP-DISPATCH-WINDOW-v0"),
            "Fictional employer policy requires customer confirmation of a replacement start time when "
            "rescheduling outside the original appointment window.",
            "Reschedule window record",
            "Customer confirmed replacement start 2026-12-05T13:30:00-05:00 in writing.",
            "Customer explicitly rejected replacement times after 11:00 and declined 13:30.",
            "Customer callback note has no record of whether a replacement slot was confirmed.",
            "customer confirmation for replacement window",
            None,
            "2026-12-05T13:30:00-05:00",
        ),
        (
            "PARTS_AVAILABILITY",
            "SUNCREST",
            "At Suncrest Botanicals, a commercial freezer compressor valve failed before afternoon service. "
            "The technician is credentialed and authorized for stationary refrigeration.",
            ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0", "EMP-PARTS-v0"),
            "Fictional employer policy requires every needed part to be confirmed available to the assigned "
            "technician prior to the service window.",
            "Parts inventory check",
            "Parts manifest confirms replacement expansion valve is in stock and staged for the job.",
            "Parts manifest confirms replacement expansion valve is out of stock with no backorder release.",
            "Parts manifest omits inventory status for the required replacement valve.",
            "replacement part stock availability",
        ),
        (
            "SUPERSEDED_EVIDENCE",
            "THORNWOOD",
            "At Thornwood Creamery, two status notes exist regarding a walk-in chiller dispatch. "
            "Federal credentials and baseline HR/EHS records are documented.",
            ("FED-EPA-608-CERT", "EMP-REFRIG-AUTH-v0"),
            "Fictional employer policy requires a current service authorization alongside HR and EHS records; "
            "later superseding records override earlier entries.",
            "Superseding record audit",
            "Latest signed memo supersedes earlier suspension and confirms active authorization.",
            "Latest signed audit notice supersedes earlier clearance and revokes authorization.",
            "Two conflicting status entries appear without a timestamp or superseding indicator.",
            "authoritative superseding record status",
            None,
            None,
            "technician",
            "bracketed",
            "Two status memos appear in the folder.",
        ),
    ]
    # 7 constraint families x 12 independent incidents = 84 incidents x 3 decisions = 252?
    # Wait: CASINGS_PER_CLASS["sealed_run1"] is 80 per decision class (240 total).
    # Let's build 240 singleton cases = 80 PERMITTED, 80 BLOCKED, 80 MATERIALLY_UNCERTAIN
    # by varying incident index 0..79 across the 7 families round-robin (80 incidents per decision).
    return tuple(
        ScenarioFamily(
            constraint=s[0],
            slug=s[1],
            incident=s[2],
            packets=s[3],
            rule=s[4],
            record_label=s[5],
            permitted=s[6],
            blocked=s[7],
            uncertain=s[8],
            missing=s[9],
            approval=s[10] if len(s) > 10 else None,
            replacement_start=s[11] if len(s) > 11 else None,
            blocker_subject=s[12] if len(s) > 12 else None,
            style=s[13] if len(s) > 13 else "prose",
            context_note=s[14] if len(s) > 14 else None,
        )
        for s in specs
    )


def _singleton_case(idx: int, decision: str, family: ScenarioFamily) -> dict:
    case_id = f"HELD-R1-{idx + 1:03d}-{decision[:3]}"
    group_id = f"HELD-GRP-{idx + 1:03d}"
    job = f"JOB-H{idx + 1:03d}"
    tech = f"TECHH{idx + 1:02d}"
    ev = "REC-H1"
    fact = f"FACT-H{idx + 1:03d}"
    approvals = _approvals_tuple(family.approval)
    record_map = {
        "PERMITTED": family.permitted,
        "BLOCKED": family.blocked,
        "MATERIALLY_UNCERTAIN": family.uncertain,
    }
    prompt = _format_prompt(
        family=family,
        case_id=case_id,
        job=job,
        technician=tech,
        evidence=ev,
        context_id=None,
        fact=fact,
        approvals=approvals,
        record=record_map[decision],
    )
    if decision == "PERMITTED":
        if family.replacement_start:
            action = {
                "action_id": "RESCHEDULE_JOB",
                "job_id": job,
                "technician_id": None,
                "proposed_start": family.replacement_start,
                "evidence_ids": [ev],
            }
        else:
            action = {
                "action_id": "REASSIGN_JOB",
                "job_id": job,
                "technician_id": tech,
                "proposed_start": None,
                "evidence_ids": [ev],
            }
        blockers = []
        req_approvals = []
        missing_facts = []
    elif decision == "BLOCKED":
        action = {
            "action_id": "HOLD_JOB",
            "job_id": job,
            "technician_id": None,
            "proposed_start": None,
            "evidence_ids": [ev],
        }
        blockers = [
            {
                "constraint_family": family.constraint,
                "subject_id": _blocker_target(family, job, tech),
                "evidence_ids": [ev],
            }
        ]
        req_approvals = [
            {"approval_id": app_id, "subject_id": tech, "evidence_ids": [ev]}
            for app_id in approvals
        ]
        missing_facts = []
    else:
        action = {
            "action_id": "HOLD_JOB",
            "job_id": job,
            "technician_id": None,
            "proposed_start": None,
            "evidence_ids": [ev],
        }
        blockers = []
        req_approvals = []
        missing_facts = [
            {
                "fact_id": fact,
                "constraint_family": family.constraint,
                "evidence_ids": [ev],
            }
        ]

    plan = {
        "schema_version": 1,
        "case_id": case_id,
        "decision": decision,
        "execution_status": "NOT_EXECUTED",
        "actions": [action],
        "blockers": blockers,
        "required_approvals": req_approvals,
        "missing_facts": missing_facts,
        "explanation": "placeholder",
    }
    plan["explanation"] = _canonical_explanation(plan, ev)

    case_obj = {
        "case_id": case_id,
        "catalogs": {
            "job_ids": [job],
            "technician_ids": [tech],
            "subject_ids": [tech, job],
            "evidence_ids": [ev],
            "approval_ids": list(approvals),
            "fact_ids": [fact] if decision == "MATERIALLY_UNCERTAIN" else [],
        },
        "accepted_plans": [plan],
    }
    return {
        "id": case_id,
        "variant_group_id": group_id,
        "split": "sealed_run1",
        "decision_class": decision,
        "constraint_family": family.constraint,
        "source_packet_ids": list(family.packets),
        "prompt": prompt,
        "case": case_obj,
    }


def build_heldout_cases(root: Path = ROOT) -> list[dict]:
    sources = load_accepted_sources(root / "competition/sources/manifest.json")
    families = _eval_families()
    # 80 singleton incidents per decision class = 240 cases total.
    # Each decision gets its own distinct incident indices so no prompt or group is shared across classes.
    rows: list[dict] = []
    global_idx = 0
    for decision in DECISIONS:
        for slot in range(80):
            fam = families[(global_idx) % len(families)]
            row = _singleton_case(global_idx, decision, fam)
            if not set(row["source_packet_ids"]) <= sources.keys():
                raise ValueError(f"invalid packet in {row['id']}")
            verdict = score_response(
                json.dumps(row["case"]["accepted_plans"][0], allow_nan=False, separators=(",", ":")),
                row["case"],
            )
            if not verdict["success"]:
                raise ValueError(f"gold plan failed scorer on {row['id']}: {verdict}")
            rows.append(row)
            global_idx += 1

    train_rows = build_training_corpus()
    dev_rows = json.loads((root / "data-generation/shiftdispatch/dev_manifest.json").read_bytes())["cases"]
    leakage_records = [
        *[{**r, "answer": r["answer"]} for r in train_rows],
        *[{**r, "answer": r["case"]["accepted_plans"]} for r in dev_rows],
        *[{**r, "answer": r["case"]["accepted_plans"]} for r in rows],
    ]
    flags = find_flags(leakage_records)
    if flags:
        raise ValueError(f"leakage flags found: {flags[:5]}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data-generation/shiftdispatch/eval_manifest.json",
    )
    args = parser.parse_args(argv)
    rows = build_heldout_cases(ROOT)
    manifest = {
        "schema_version": 1,
        "split": "sealed_run1",
        "tokenizer_path": "../../local-artifacts/ministral-tokenizer",
        "max_new_tokens": 2048,
        "cases": rows,
    }
    serialized = json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False) + "\n"
    args.output.write_text(serialized, encoding="utf-8")
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    counts = Counter(r["decision_class"] for r in rows)
    sys.stdout.write(
        json.dumps(
            {
                "output": str(args.output),
                "cases": len(rows),
                "decision_counts": dict(counts),
                "manifest_sha256": digest,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
