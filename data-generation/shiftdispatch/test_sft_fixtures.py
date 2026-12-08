"""Exercise the offline ShiftDispatch generation and acceptance gates."""

import json
from collections import Counter
from pathlib import Path
from shutil import copytree

import pytest
from build_sft_fixtures import (
    ANSWER_KEY_ORDER,
    DECISIONS,
    JOB_SCOPED_FAMILIES,
    SOURCE_CLASSES,
    build_candidates,
    build_training_corpus,
    canonical_system_message,
    load_accepted_sources,
    main,
    verify_candidates,
)

from competition.evaluation.shift_dispatch_scorer import score_response

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "competition/sources"
DEV = ROOT / "data-generation/shiftdispatch/dev_manifest.json"


@pytest.fixture
def corpus():
    return (
        build_candidates(),
        load_accepted_sources(SOURCE_DIR / "manifest.json"),
        json.loads(DEV.read_bytes())["cases"],
    )


def test_source_grounded_family_matrix_and_gold(corpus):
    rows, sources, dev = corpus
    report = verify_candidates(rows, sources, dev)
    assert report["rows"] == report["scorer_passes"] == 21
    assert report["unresolved_dev_leakage_flags"] == 0
    assert report["dev_rows_compared"] == 60
    assert set(sources) == set(SOURCE_CLASSES)
    assert {packet for row in rows for packet in row["source_packet_ids"]} == set(SOURCE_CLASSES)
    assert {row["split"] for row in rows} == {"train"}
    assert report["decision_class_counts"] == dict.fromkeys(DECISIONS, 7)
    assert len(report["constraint_family_group_counts"]) == 7
    assert set(Counter(row["variant_group_id"] for row in rows).values()) == {3}

    approval = next(
        row for row in rows if row["constraint_family"] == "APPROVAL" and row["decision_class"] == "BLOCKED"
    )
    assert approval["answer"]["required_approvals"][0]["approval_id"] == "EHS-SCOPE"
    window = next(
        row
        for row in rows
        if row["constraint_family"] == "APPOINTMENT_WINDOW" and row["decision_class"] == "PERMITTED"
    )
    assert window["answer"]["actions"][0]["proposed_start"] == "2026-12-19T16:15:00Z"
    unknown = [row for row in rows if row["decision_class"] == "MATERIALLY_UNCERTAIN"]
    assert all(
        row["answer"]["missing_facts"] and row["answer"]["actions"][0]["action_id"] == "HOLD_JOB" for row in unknown
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update(split="dev"), "outside train"),
        (lambda row: row.update(decision_class="BLOCKED"), "one row per decision class"),
        (lambda row: row["source_packet_ids"].append("EMP-UNKNOWN-v0"), "unaccepted"),
        (lambda row: row.update(prompt=row["prompt"] + " FED-UNKNOWN-v0"), "packet IDs differ"),
        (lambda row: row.update(prompt=row["prompt"].replace("WO-QUAYSIDE", "OTHER")), "catalog ID"),
        (lambda row: row["answer"]["actions"][0].update(action_id="HOLD_JOB"), "scorer rejected"),
    ],
)
def test_verifier_refuses_bad_training_rows(corpus, mutate, message):
    rows, sources, dev = corpus
    mutate(rows[0])
    with pytest.raises(ValueError, match=message):
        verify_candidates(rows, sources, dev)


def test_missing_family_fails_even_if_remaining_families_balance(corpus):
    rows, sources, dev = corpus
    with pytest.raises(ValueError, match="seven constraint families"):
        verify_candidates(rows[3:], sources, dev)


@pytest.mark.parametrize("kind", ["EXACT", "CROSS_SPLIT_FAMILY"])
def test_cross_split_flags_stop_export(corpus, kind):
    rows, sources, dev = corpus
    victim = dict(dev[0])
    if kind == "EXACT":
        victim["prompt"] = rows[0]["prompt"]
    else:
        victim["variant_group_id"] = rows[0]["variant_group_id"]
    with pytest.raises(ValueError, match=kind):
        verify_candidates(rows, sources, [victim, *dev[1:]])


def test_source_hash_drift_fails_closed(tmp_path):
    source_dir = tmp_path / "sources"
    copytree(SOURCE_DIR, source_dir)
    manifest = source_dir / "manifest.json"
    packet = json.loads(manifest.read_bytes())["packets"][0]
    path = source_dir / packet["path"]
    path.write_bytes(path.read_bytes() + b"\nEdited after acceptance.\n")
    with pytest.raises(ValueError, match="byte hash differs"):
        load_accepted_sources(manifest)


def test_dry_run_writes_nothing_and_export_is_scorer_valid(tmp_path, capsys):
    main(["--dry-run"])
    dry_run = json.loads(capsys.readouterr().out)
    assert not list(tmp_path.iterdir())
    output = tmp_path / "fixture-run"
    main(["--fixture-output-dir", str(output)])
    assert json.loads(capsys.readouterr().out) == dry_run
    assert {path.name for path in output.iterdir()} == {"fixtures.jsonl", "conversations.jsonl", "verification.json"}
    fixtures = [json.loads(line) for line in (output / "fixtures.jsonl").read_text().splitlines()]
    conversations = [json.loads(line) for line in (output / "conversations.jsonl").read_text().splitlines()]
    assert len(fixtures) == len(conversations) == 21
    for fixture, row in zip(fixtures, conversations, strict=True):
        assert set(row) == {"prompt"}
        assert [message["role"] for message in row["prompt"]] == ["system", "user", "assistant"]
        system, user, assistant = [message["content"] for message in row["prompt"]]
        assert "current_date: 2026-12-04" in system.splitlines()
        assert "Output schema:" in system
        assert user == fixture["prompt"]
        assert score_response(assistant, fixture["case"])["success"] is True


def test_overlay_outputs_cannot_be_written_inside_the_checkout():
    with pytest.raises(SystemExit) as error:
        main(["--fixture-output-dir", str(ROOT / "forbidden-fixture-output")])
    assert error.value.code == 2
    assert not (ROOT / "forbidden-fixture-output").exists()


def test_blocker_subjects_match_technician_vs_job_domain_contract(corpus):
    rows, _, _ = corpus
    for row in rows:
        if row["decision_class"] != "BLOCKED":
            continue
        blocker = row["answer"]["blockers"][0]
        catalogs = row["case"]["catalogs"]
        expected = (
            catalogs["job_ids"][0]
            if row["constraint_family"] in JOB_SCOPED_FAMILIES
            else catalogs["technician_ids"][0]
        )
        assert blocker["subject_id"] == expected


def test_full_420_row_sft_corpus_passes_scorer_schema_order_and_leakage(tmp_path, capsys):
    sources = load_accepted_sources(SOURCE_DIR / "manifest.json")
    dev = json.loads(DEV.read_bytes())["cases"]
    rows = build_training_corpus()
    report = verify_candidates(rows, sources, dev, fixture_only=False)
    assert report["rows"] == report["scorer_passes"] == 420
    assert report["fixture_only"] is False
    assert report["unresolved_dev_leakage_flags"] == 0
    assert report["decision_class_counts"] == dict.fromkeys(DECISIONS, 140)
    assert set(report["constraint_family_group_counts"].values()) == {20}

    output = tmp_path / "sft-corpus"
    main(["--corpus-output-dir", str(output)])
    printed = json.loads(capsys.readouterr().out)
    assert printed["rows"] == 420
    conversations = [json.loads(line) for line in (output / "conversations.jsonl").read_text().splitlines()]
    assert len(conversations) == 420
    expected_system = canonical_system_message(ROOT)
    for fixture, conv in zip(rows, conversations, strict=True):
        system, user, assistant = [msg["content"] for msg in conv["prompt"]]
        assert system == expected_system
        assert user == fixture["prompt"]
        assert "```" not in assistant and "$schema" not in assistant and "$id" not in assistant
        parsed = json.loads(assistant)
        assert tuple(parsed.keys()) == ANSWER_KEY_ORDER
        assert score_response(assistant, fixture["case"])["success"] is True
        if fixture["decision_class"] == "BLOCKED":
            blocker = parsed["blockers"][0]
            catalogs = fixture["case"]["catalogs"]
            expected = (
                catalogs["job_ids"][0]
                if fixture["constraint_family"] in JOB_SCOPED_FAMILIES
                else catalogs["technician_ids"][0]
            )
            assert blocker["subject_id"] == expected
