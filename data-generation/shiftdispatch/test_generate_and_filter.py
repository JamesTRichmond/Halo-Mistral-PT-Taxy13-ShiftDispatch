"""Check the RLVR rollout scorer, reward shaping and held-out separation of the offline GRPO pool."""

import json
from pathlib import Path

import pytest
from build_sft_fixtures import build_candidates, serialize_answer
from generate_and_filter_shiftdispatch import (
    SCHEMA_REWARD,
    SEMANTIC_REWARD,
    STRICT_REWARD,
    build_offline_row,
    load_cases,
    load_heldout_fingerprints,
    prompt_fingerprint,
    reject_leakage,
    shaped_reward,
)
from test_sft_fixtures import DEV

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data-generation/shiftdispatch/eval_manifest.json"


@pytest.fixture(scope="module")
def verified_rows(tmp_path_factory):
    rows = build_candidates()
    out = tmp_path_factory.mktemp("cases")
    path = out / "fixtures.jsonl"
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return rows, path


def test_load_cases_verifies_gold(verified_rows):
    rows, path = verified_rows
    cases = load_cases([path])
    assert set(cases) == {row["id"] for row in rows}


def test_load_cases_rejects_broken_gold(verified_rows, tmp_path):
    rows, path = verified_rows
    broken = dict(rows[0])
    broken = {**broken, "answer": {**broken["answer"], "decision": "PERMITTED"}}
    if broken["answer"]["decision"] == rows[0]["answer"]["decision"]:
        broken["answer"] = {**broken["answer"], "decision": "BLOCKED"}
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scorer rejected"):
        load_cases([bad])


def test_shaped_reward_stages(verified_rows):
    rows, _ = verified_rows
    row = rows[0]
    gold = serialize_answer(row["answer"])
    assert shaped_reward(gold, row["case"]) == (STRICT_REWARD, "STRICT_SUCCESS")
    assert shaped_reward("not json", row["case"]) == (0.0, "JSON")
    minimal = json.dumps({"schema_version": 1})
    assert shaped_reward(minimal, row["case"]) == (SCHEMA_REWARD, "SCHEMA")
    flipped = json.loads(gold)
    flipped["decision"] = "MATERIALLY_UNCERTAIN" if flipped["decision"] != "MATERIALLY_UNCERTAIN" else "BLOCKED"
    reward, stage = shaped_reward(json.dumps(flipped), row["case"])
    assert reward == SEMANTIC_REWARD and stage == "SEMANTIC"


def test_offline_row_shape(verified_rows):
    rows, _ = verified_rows
    row = rows[0]
    system = "system"
    entry = build_offline_row(system, row, ["a", "b"], [STRICT_REWARD, SEMANTIC_REWARD])
    assert set(entry) == {"prompt", "completions", "rewards"}
    assert entry["prompt"][0] == {"role": "system", "content": system}
    assert entry["prompt"][1] == {"role": "user", "content": row["prompt"]}
    assert entry["completions"] == [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]]
    assert entry["rewards"] == [STRICT_REWARD, SEMANTIC_REWARD]


def test_heldout_rejection(verified_rows, tmp_path):
    rows, path = verified_rows
    cases = load_cases([path])
    blocked_ids, blocked_prompts = load_heldout_fingerprints([EVAL, DEV])
    reject_leakage(cases, blocked_ids, blocked_prompts)

    train_row = rows[0]
    manifest = json.loads(EVAL.read_bytes())
    manifest["cases"][0]["prompt"] = train_row["prompt"]
    leaked = tmp_path / "leaked_manifest.json"
    leaked.write_text(json.dumps(manifest), encoding="utf-8")
    leaked_ids, leaked_prompts = load_heldout_fingerprints([leaked])
    with pytest.raises(ValueError, match="overlap held-out material"):
        reject_leakage(cases, leaked_ids, leaked_prompts)


def test_prompt_fingerprint_normalizes():
    assert prompt_fingerprint("  Foo\tBAR ") == prompt_fingerprint("foo bar")


def test_heldout_fingerprints_cover_the_manifests():
    blocked_ids, _ = load_heldout_fingerprints([EVAL, DEV])
    assert len(blocked_ids) == 300
    assert "HELD-R1-001-PER" in blocked_ids
