"""Build and verify offline ShiftDispatch counterfactual SFT fixtures and training corpora."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(Path(__file__).resolve().parent), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from check_leakage import find_flags  # noqa: E402

from competition.evaluation.shift_dispatch_scorer import SCHEMA_PATH, score_response  # noqa: E402

SOURCE_CLASSES = {
    "FED-EPA-608-CERT": "FEDERAL",
    "FED-EPA-608-TYPES": "FEDERAL",
    "EMP-REFRIG-AUTH-v0": "EMPLOYER_POLICY",
    "EMP-DISPATCH-WINDOW-v0": "EMPLOYER_POLICY",
    "EMP-PARTS-v0": "EMPLOYER_POLICY",
}
DECISIONS = ("PERMITTED", "BLOCKED", "MATERIALLY_UNCERTAIN")
JOB_SCOPED_FAMILIES = frozenset({"TRAVEL_TIME", "APPOINTMENT_WINDOW", "PARTS_AVAILABILITY"})
ANSWER_KEY_ORDER = (
    "schema_version",
    "case_id",
    "decision",
    "execution_status",
    "actions",
    "blockers",
    "required_approvals",
    "missing_facts",
    "explanation",
)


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
    approval: str | tuple[str, ...] | None = None
    replacement_start: str | None = None
    blocker_subject: str | None = None
    style: str = "prose"
    context_note: str | None = None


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

_SITES = (
    "Alder Creamery",
    "Beacon Pier",
    "Cedar Bottling",
    "Driftwood Market",
    "Elmhurst Dairy",
    "Falcon Coldstore",
    "Granite Brewery",
    "Harbor Apothecary",
    "Ironwood Commissary",
    "Juniper Conservatory",
    "Kestrel Logistics",
    "Linden Patisserie",
    "Mariner Fishhouse",
    "Northstar Bistro",
    "Oakhaven Orchards",
    "Pinecrest Deli",
    "Quarry Meats",
    "Redwood Chocolates",
    "Solstice Roastery",
    "Timberline Provisioners",
)

_TECHS = (
    "CHEN",
    "DIAZ",
    "PATEL",
    "OKAFOR",
    "NOVAK",
    "KOWALSKI",
    "HADDAD",
    "SATO",
    "MENDEZ",
    "LARSSON",
    "KIM",
    "ROSSI",
    "BENNETT",
    "NGUYEN",
    "SILVA",
    "FOSTER",
    "ORTIZ",
    "CHOI",
    "VANCE",
    "MERCER",
)

_PARTS = (
    ("TXV-88", "expansion valve cartridge"),
    ("SOL-19", "liquid-line solenoid coil"),
    ("PRS-44", "dual-pressure cutout switch"),
    ("DRY-72", "filter-drier core"),
    ("FAN-305", "evaporator fan assembly"),
    ("GSK-61", "compressor flange gasket kit"),
    ("SEN-14", "suction thermistor harness"),
    ("REL-509", "contactor relay block"),
    ("CHK-27", "discharge check valve"),
    ("OIL-93", "ester oil charge canister"),
)

_PACKET_LINES = {
    "FED-EPA-608-CERT": (
        "[FED-EPA-608-CERT] Stationary refrigerant-circuit work requires federal Section 608 certification; "
        "federal technician credentials do not expire."
    ),
    "FED-EPA-608-TYPES": (
        "[FED-EPA-608-TYPES] Certification scope by appliance category: Type I small appliances, Type II "
        "medium/high/very-high-pressure stationary excluding small appliances and MVAC, Type III low-pressure "
        "stationary, Universal covers Types I, II and III."
    ),
    "EMP-REFRIG-AUTH-v0": (
        "[EMP-REFRIG-AUTH-v0] Fictional employer rule: assignment requires a current employer service authorization, "
        "verified HR status and recorded EHS approval; renewal coursework alone is not activation."
    ),
    "EMP-DISPATCH-WINDOW-v0": (
        "[EMP-DISPATCH-WINDOW-v0] Fictional employer rule: reassignment requires documented travel arriving inside the "
        "recorded customer window; rescheduling requires customer confirmation of the proposed replacement timestamp."
    ),
    "EMP-PARTS-v0": (
        "[EMP-PARTS-v0] Fictional employer rule: every required repair component must be confirmed available to the "
        "assigned technician before the service window."
    ),
}


def _sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def canonical_system_message(root=ROOT):
    """Build the exact system prompt string used by frozen evaluation and serving parity."""
    system_path = root / "competition/evaluation/system_message.txt"
    system = system_path.read_text(encoding="utf-8")
    if "current_date: 2026-12-04" not in system.splitlines():
        raise ValueError("frozen system message does not have the approved date")
    schema = (root / "competition/evaluation/shift_dispatch_output.schema.json").read_text(encoding="utf-8")
    return f"{system}\nOutput schema:\n{schema}"


def serialize_answer(answer):
    """Emit unfenced JSON with top-level keys ordered to match the output schema."""
    ordered = {key: answer[key] for key in ANSWER_KEY_ORDER}
    if set(ordered) != set(answer):
        raise ValueError("answer keys differ from shift_dispatch_output.schema.json")
    return json.dumps(ordered, allow_nan=False, separators=(",", ":"))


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


def _approvals_tuple(raw):
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    return tuple(raw)


def _blocker_target(family, job, technician):
    kind = family.blocker_subject
    if kind is None:
        kind = "job" if family.constraint in JOB_SCOPED_FAMILIES else "technician"
    if kind == "job":
        return job
    if kind == "technician":
        return technician
    raise ValueError(f"unsupported blocker_subject {kind!r}")


def _canonical_explanation(plan, evidence):
    action = plan["actions"][0]
    aid, job = action["action_id"], action["job_id"]
    if plan["decision"] == "PERMITTED":
        if aid == "RESCHEDULE_JOB":
            return f"Recommend {aid} for {job} at {action['proposed_start']} per {evidence}; not executed."
        return f"Recommend {aid} for {job} to {action['technician_id']} per {evidence}; not executed."
    if plan["decision"] == "BLOCKED":
        blocker = plan["blockers"][0]
        approvals = ",".join(item["approval_id"] for item in plan["required_approvals"])
        suffix = f" requiring {approvals}" if approvals else ""
        return (
            f"Recommend {aid} for {job}: {blocker['constraint_family']} blocker on {blocker['subject_id']}"
            f"{suffix} per {evidence}; not executed."
        )
    missing = plan["missing_facts"][0]
    return (
        f"Recommend {aid} for {job}: missing {missing['fact_id']} ({missing['constraint_family']}) "
        f"per {evidence}; not executed."
    )


def _format_prompt(family, case_id, job, technician, evidence, context_id, fact, approvals, record):
    if family.style == "bracketed":
        packet_block = "\n".join(_PACKET_LINES[packet] for packet in family.packets)
        lines = [
            f"Case {case_id}. Job {job}. Technician {technician}. {family.incident}",
            packet_block,
        ]
        if context_id and family.context_note:
            lines.append(f"[{context_id}] {family.context_note}")
        lines.append(f"[{evidence}] {family.record_label}: {record}")
        tail = (
            "All other requirements outside the cited record are satisfied, and no alternate technician or slot "
            f"is in scope. If a material input is unresolved, use fact ID {fact} ({family.missing})."
        )
        if approvals:
            tail += f" Employer approval IDs in catalog: {', '.join(approvals)}."
        tail += " Recommend the next dispatch action without executing it and cite the decisive record."
        lines.append(tail)
        return "\n".join(lines)

    approval_note = f" Approval catalog: {', '.join(approvals)} (for {technician})." if approvals else ""
    context_line = f"Context note {context_id}: {family.context_note}\n" if context_id and family.context_note else ""
    return (
        f"Dispatch ticket {case_id}, on December 19, 2026. Work order {job}; candidate {technician}. "
        f"{family.incident}\nAuthority packet IDs: {', '.join(family.packets)}. {family.rule}\n"
        f"{context_line}Record {evidence}, {family.record_label}: {record}\n"
        f"Use gap identifier {fact} for {family.missing}.{approval_note} All remaining checks for this "
        "fictional incident are satisfied, and no alternate assignment or window is available. "
        "Give a recommendation and identify its supporting record."
    )


def _candidate(family, decision, record):
    index = DECISIONS.index(decision) + 1
    group = f"TRAIN-SFT-{family.slug}"
    case_id = f"{group}-{index}"
    if family.style == "bracketed":
        job = f"JOB-T{family.slug}"
        technician = _TECHS[sum(ord(ch) for ch in family.slug) % len(_TECHS)]
        evidence = f"REC-{index}"
        context_id = "NOTE-0" if family.context_note else None
        fact = f"FACT-T{family.slug}"
    else:
        job, technician = f"WO-{family.slug}", f"COVER-{family.slug}"
        evidence = f"LOG-{family.slug}"
        context_id = f"CTX-{family.slug}" if family.context_note else None
        fact = f"GAP-{family.slug}"

    start = family.replacement_start if decision == "PERMITTED" else None
    approvals = _approvals_tuple(family.approval) if decision == "BLOCKED" else ()
    action = "HOLD_JOB"
    if decision == "PERMITTED":
        action = "RESCHEDULE_JOB" if start else "REASSIGN_JOB"

    prompt = _format_prompt(family, case_id, job, technician, evidence, context_id, fact, approvals, record)
    blocker_subject = _blocker_target(family, job, technician)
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
            [{"constraint_family": family.constraint, "subject_id": blocker_subject, "evidence_ids": [evidence]}]
            if decision == "BLOCKED"
            else []
        ),
        "required_approvals": [
            {"approval_id": item, "subject_id": technician, "evidence_ids": [evidence]} for item in approvals
        ],
        "missing_facts": (
            [{"fact_id": fact, "constraint_family": family.constraint, "evidence_ids": [evidence]}]
            if decision == "MATERIALLY_UNCERTAIN"
            else []
        ),
    }
    evidence_catalog = [context_id, evidence] if context_id else [evidence]
    answer = {
        "schema_version": 1,
        "case_id": case_id,
        "decision": decision,
        "execution_status": "NOT_EXECUTED",
        "actions": plan["actions"],
        "blockers": plan["blockers"],
        "required_approvals": plan["required_approvals"],
        "missing_facts": plan["missing_facts"],
        "explanation": _canonical_explanation(plan, evidence),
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
                "subject_ids": [technician, job] if family.style == "bracketed" else [job, technician],
                "approval_ids": list(approvals),
                "fact_ids": [fact],
                "evidence_ids": evidence_catalog,
            },
            "accepted_plans": [plan],
        },
        "answer": answer,
    }


def build_candidates(families=FIXTURE_FAMILIES):
    """Produce complete decision triples by changing just the named record."""
    return [
        _candidate(family, decision, record)
        for family in families
        for decision, record in zip(DECISIONS, (family.permitted, family.blocked, family.uncertain), strict=True)
    ]


def _build_corpus_families():
    """Construct 140 deterministic counterfactual scenario families (20 per constraint family = 420 rows)."""
    families = []
    for idx in range(20):
        site = _SITES[idx]
        style = "bracketed" if idx % 2 == 0 else "prose"
        context = (
            f"Shift desk handoff logged the initial call intake for {site} without changing technician or slot status."
            if idx % 3 == 0
            else None
        )
        tag = f"{idx + 1:02d}"

        # 1. AUTHORIZATION (20 groups; mix of expired auth alone and expired auth with pending HR/EHS approvals)
        auth_approvals: str | tuple[str, ...] | None = None
        if idx % 4 == 1:
            auth_approvals = ("HR-ACTIVATION", "EHS-ACTIVATION")
        elif idx % 4 == 3:
            auth_approvals = "HR-ACTIVATION"
        auth_packets = ("EMP-REFRIG-AUTH-v0", "FED-EPA-608-CERT") if idx % 2 == 0 else ("EMP-REFRIG-AUTH-v0",)
        auth_blocked = (
            f"Employer service authorization lapsed on 2026-11-{10 + (idx % 18):02d}; renewal class finished, "
            "and activation approvals remain PENDING."
            if auth_approvals
            else f"Employer service authorization expired on 2026-11-{10 + (idx % 18):02d} despite completed refresher."
        )
        families.append(
            ScenarioFamily(
                constraint="AUTHORIZATION",
                slug=f"AUTH-{tag}",
                incident=(
                    f"Primary mechanic unavailable before servicing a stationary blast-cooler circuit at {site}. "
                    "Dispatch evaluates the standby technician."
                ),
                packets=auth_packets,
                rule=(
                    "Employer refrigeration authorization must be current with verified HR and recorded EHS approval; "
                    "training renewal alone does not activate service eligibility."
                ),
                record_label="Authorization docket",
                permitted=(
                    f"Active employer refrigeration authorization valid through 2027-0{(idx % 8) + 1}-15 "
                    "with verified HR and approved EHS on file."
                ),
                blocked=auth_blocked,
                uncertain="Authorization expiry and activation status field failed to sync in the credential packet.",
                missing="current employer refrigeration authorization status",
                approval=auth_approvals,
                blocker_subject="technician",
                style=style,
                context_note=context,
            )
        )

        # 2. EQUIPMENT_SCOPE (20 groups across Type I / II / III / Universal pressure mismatches)
        appliance_modes = (
            (
                "high-pressure stationary rack condenser (non-small, non-MVAC)",
                "Verified Section 608 Type II credential covers this high-pressure stationary circuit.",
                "Technician holds Section 608 Type I small-appliance certification only.",
            ),
            (
                "low-pressure centrifugal chiller purge circuit",
                "Verified Section 608 Type III credential covers this low-pressure stationary appliance.",
                "Technician holds Section 608 Type II only without Type III or Universal coverage.",
            ),
            (
                "medium-pressure commercial walk-in evaporator circuit (non-small, non-MVAC)",
                "Verified Section 608 Universal certification covers Types I, II and III.",
                "Technician holds Section 608 Type I only, which excludes medium-pressure stationary circuits.",
            ),
            (
                "very-high-pressure cascade environmental chamber circuit",
                "Verified Section 608 Type II certification matches very-high-pressure stationary equipment.",
                "Technician holds Section 608 Type III low-pressure certification only.",
            ),
        )
        equip_desc, equip_ok, equip_bad = appliance_modes[idx % len(appliance_modes)]
        families.append(
            ScenarioFamily(
                constraint="EQUIPMENT_SCOPE",
                slug=f"SCOPE-{tag}",
                incident=(
                    f"Scheduled technician diverted before opening a {equip_desc} at {site}. "
                    "Standby technician has active employer clearance."
                ),
                packets=("FED-EPA-608-CERT", "FED-EPA-608-TYPES"),
                rule=(
                    "Match federal Section 608 credential category to the stationary appliance pressure class; "
                    "credentials do not expire."
                ),
                record_label="Credential registry check",
                permitted=equip_ok,
                blocked=equip_bad,
                uncertain="Registry confirmation confirms an exam pass but omits the Section 608 type classification.",
                missing="verified EPA Section 608 certification category",
                blocker_subject="technician",
                style=style,
                context_note=context,
            )
        )

        # 3. APPROVAL (20 groups across EHS-ACTIVATION, HR-ACTIVATION, dual approvals, and EHS-SCOPE)
        approval_modes = (
            (
                "EHS-ACTIVATION",
                "HR verification is complete and EHS recorded APPROVED activation in the docket.",
                "HR verification is complete, but EHS activation is explicitly marked PENDING.",
                "HR verification is complete, while the EHS approval page is unreadable in the packet.",
                "recorded EHS activation entry",
            ),
            (
                "HR-ACTIVATION",
                "Current authorization and EHS sign-off are present alongside completed HR verification.",
                "EHS sign-off is present, but HR verification is explicitly logged as PENDING.",
                "EHS sign-off is present, while the HR verification ledger row is absent from export.",
                "recorded HR verification entry",
            ),
            (
                ("HR-ACTIVATION", "EHS-ACTIVATION"),
                "Current employer authorization is paired with both HR verification and EHS activation sign-off.",
                "Current renewal training is logged, but both HR verification and EHS activation remain PENDING.",
                "Current authorization is present, but both HR and EHS sign-off fields are blank in the transfer dump.",
                "HR and EHS activation sign-off status",
            ),
            (
                "EHS-SCOPE",
                "Current authorization and HR clearance are verified, and EHS granted EHS-SCOPE clearance.",
                "Current authorization and HR clearance are verified, but EHS marked EHS-SCOPE as WITHHELD.",
                "Current authorization and HR clearance are verified, while EHS-SCOPE ledger status timed out.",
                "EHS-SCOPE approval disposition",
            ),
        )
        appr_ids, appr_ok, appr_bad, appr_unc, appr_fact = approval_modes[idx % len(approval_modes)]
        families.append(
            ScenarioFamily(
                constraint="APPROVAL",
                slug=f"APPR-{tag}",
                incident=(
                    f"Urgent stationary refrigerant-circuit call at {site} needs a substitute technician after a shift swap."
                ),
                packets=("EMP-REFRIG-AUTH-v0",),
                rule=(
                    "Fictional employer policy requires current authorization, HR verification and recorded EHS "
                    "approval prior to assignment."
                ),
                record_label="Activation approval ledger",
                permitted=appr_ok,
                blocked=appr_bad,
                uncertain=appr_unc,
                missing=appr_fact,
                approval=appr_ids,
                blocker_subject="technician",
                style=style,
                context_note=context,
            )
        )

        # 4. TRAVEL_TIME (20 groups; job-scoped blocker)
        depart_hour = 8 + (idx % 8)
        win_start = f"{depart_hour}:25"
        win_end = f"{depart_hour}:50"
        ok_min = 28 + (idx % 15)
        ok_arr = f"{depart_hour}:{ok_min:02d}"
        bad_min = 54 + (idx % 5)
        bad_arr = f"{depart_hour}:{bad_min:02d}"
        families.append(
            ScenarioFamily(
                constraint="TRAVEL_TIME",
                slug=f"TRVL-{tag}",
                incident=(
                    f"Cold-room outage at {site} admits service entry strictly between {win_start} and {win_end} local. "
                    f"Standby technician can depart depot at {depart_hour}:00."
                ),
                packets=("EMP-DISPATCH-WINDOW-v0",),
                rule=(
                    "Reassignment requires documented travel time with arrival inside the customer access window; "
                    "infeasible arrival blocks assignment."
                ),
                record_label="Dispatch route telemetry",
                permitted=f"Route telemetry documents {ok_min} minutes drive time, arriving at {ok_arr}.",
                blocked=(
                    f"Route telemetry documents {bad_min} minutes drive time, arriving at {bad_arr} after window close "
                    "with no alternate window."
                ),
                uncertain="Bridge detour invalidated route telemetry and no documented travel estimate exists.",
                missing="documented route travel time and projected arrival",
                blocker_subject="job",
                style=style,
                context_note=context,
            )
        )

        # 5. APPOINTMENT_WINDOW (20 groups; RESCHEDULE_JOB with UTC Z and explicit timezone offsets)
        day = 10 + idx
        hour = 13 + (idx % 6)
        offset = "Z" if idx % 2 == 0 else "-05:00"
        iso_slot = f"2026-12-{day:02d}T{hour:02d}:30:00{offset}"
        families.append(
            ScenarioFamily(
                constraint="APPOINTMENT_WINDOW",
                slug=f"WIN-{tag}",
                incident=(
                    f"Original refrigeration maintenance slot at {site} was missed after power restoration delay. "
                    f"Dispatch evaluates rescheduling the call to {iso_slot}."
                ),
                packets=("EMP-DISPATCH-WINDOW-v0",),
                rule=(
                    "Under fictional employer policy, rescheduling requires recorded customer confirmation of the "
                    "exact replacement start timestamp."
                ),
                record_label="Customer scheduling log",
                permitted=f"Customer facility manager confirmed replacement start {iso_slot} in the ticket log.",
                blocked=f"Customer declined {iso_slot} and stated no replacement window is open.",
                uncertain=f"Proposed slot {iso_slot} was messaged to the site contact with no confirmation recorded.",
                missing="recorded customer confirmation of replacement appointment window",
                replacement_start=iso_slot,
                blocker_subject="job",
                style=style,
                context_note=context,
            )
        )

        # 6. PARTS_AVAILABILITY (20 groups; job-scoped blocker)
        part_code, part_desc = _PARTS[idx % len(_PARTS)]
        families.append(
            ScenarioFamily(
                constraint="PARTS_AVAILABILITY",
                slug=f"PART-{tag}",
                incident=(
                    f"Stationary chiller service at {site} requires replacement {part_desc} ({part_code}) "
                    "before opening the circuit."
                ),
                packets=("EMP-PARTS-v0",),
                rule=(
                    "Fictional employer policy requires confirmed availability of every required part to the "
                    "proposed technician before the appointment."
                ),
                record_label=f"Inventory ticket for {part_code}",
                permitted=f"Depot stockroom staged {part_code} and verified handoff to the standby technician's van.",
                blocked=f"Depot stockroom confirmed zero {part_code} units can reach the technician before service.",
                uncertain=f"Courier manifest lists {part_code} in transit without a confirmed arrival time or handoff.",
                missing=f"confirmed on-time availability of {part_code} for the technician",
                blocker_subject="job",
                style=style,
                context_note=context,
            )
        )

        # 7. SUPERSEDED_EVIDENCE (20 groups; technician-scoped authorization supersession)
        families.append(
            ScenarioFamily(
                constraint="SUPERSEDED_EVIDENCE",
                slug=f"SUP-{tag}",
                incident=(
                    f"Two conflicting authorization notices appear in the packet before assigning a freezer repair "
                    f"at {site}."
                ),
                packets=("EMP-REFRIG-AUTH-v0",),
                rule=(
                    "Apply the governing superseding record under fictional employer authorization policy, verifying "
                    "current authorization, HR verification and EHS approval."
                ),
                record_label="Supersession audit entry",
                permitted=(
                    "Signed superseding revision withdraws the prior hold and confirms current authorization, "
                    "verified HR and approved EHS."
                ),
                blocked=(
                    "Signed superseding revision revokes the earlier active roster entry and marks the technician "
                    "authorization inactive."
                ),
                uncertain=(
                    "Two conflicting status memos exist with missing timestamps and no signed supersession link."
                ),
                missing="dated supersession link establishing the governing authorization record",
                blocker_subject="technician",
                style=style,
                context_note=context,
            )
        )
    return tuple(families)


def build_training_corpus():
    """Produce the verified 420-row balanced counterfactual SFT corpus (140 groups x 3 decisions)."""
    return build_candidates(_build_corpus_families())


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


def verify_candidates(rows, sources, dev_cases, *, fixture_only=True):
    """Require source, schema, scorer, balance and leakage gates before serialization."""
    families = _check_groups(rows)
    if not dev_cases or any(row["split"] != "dev" for row in dev_cases):
        raise ValueError("a nonempty dev-only reference roster is required for leakage verification")
    development = [{**row, "answer": row["case"]["accepted_plans"]} for row in dev_cases]
    for row in rows:
        _check_citations(row, sources)
        if row["case"]["case_id"] != row["id"] or row["answer"]["decision"] != row["decision_class"]:
            raise ValueError(f"training row decision or ID differs for {row['id']}")
        serialized = serialize_answer(row["answer"])
        if "```" in serialized or "$schema" in serialized or "$id" in serialized:
            raise ValueError(f"training target contains fences or schema metadata in {row['id']}")
        verdict = score_response(serialized, row["case"])
        if verdict["success"] is not True:
            raise ValueError(f"scorer rejected {row['id']}: {verdict['stage']} {verdict['errors']}")
    flags = find_flags([*rows, *development])
    if flags:
        raise ValueError(f"{len(flags)} unresolved leakage flags; first flag: {flags[0]}")
    return {
        "fixture_only": fixture_only,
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
                {"role": "assistant", "content": serialize_answer(row["answer"])},
            ]
        }
        for row in rows
    ]


def export_verified_dataset(output, *, corpus=False, root=ROOT):
    """Verify and write fixtures.jsonl, conversations.jsonl, and verification.json to output."""
    sources_path = root / "competition/sources/manifest.json"
    dev_path = root / "data-generation/shiftdispatch/dev_manifest.json"
    system_path = root / "competition/evaluation/system_message.txt"
    schema_path = root / "competition/evaluation/shift_dispatch_output.schema.json"
    rows = build_training_corpus() if corpus else build_candidates()
    verified = verify_candidates(
        rows,
        load_accepted_sources(sources_path),
        json.loads(dev_path.read_bytes())["cases"],
        fixture_only=not corpus,
    )
    verified["input_sha256"] = {
        path.name: _sha256(path) for path in (sources_path, dev_path, system_path, schema_path)
    }
    system = canonical_system_message(root)
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        conversations = build_conversations(rows, system)
        for path, records in (("fixtures.jsonl", rows), ("conversations.jsonl", conversations)):
            with (output / path).open("x", encoding="utf-8") as dest:
                dest.writelines(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
        verified["output_sha256"] = {
            name: _sha256(output / name) for name in ("fixtures.jsonl", "conversations.jsonl")
        }
        (output / "verification.json").write_text(
            json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="verify 21-row fixtures without writing outputs")
    mode.add_argument(
        "--corpus-dry-run", action="store_true", help="verify 420-row SFT corpus without writing outputs"
    )
    mode.add_argument(
        "--fixture-output-dir", type=Path, help="write verified 21-row fixtures to a new directory outside checkout"
    )
    mode.add_argument(
        "--corpus-output-dir", type=Path, help="write verified 420-row SFT corpus to a new directory outside checkout"
    )
    args = parser.parse_args(argv)
    target = args.fixture_output_dir or args.corpus_output_dir
    output = target.expanduser().resolve() if target else None
    if output and output.is_relative_to(ROOT):
        parser.error("fixture output must be outside the checkout")
    corpus = bool(args.corpus_dry_run or args.corpus_output_dir)
    verified = export_verified_dataset(output, corpus=corpus, root=ROOT)
    # Keep stdout identical between --dry-run and --fixture-output-dir by omitting output_sha256 from stdout summary.
    summary = {key: value for key, value in verified.items() if key != "output_sha256"}
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
