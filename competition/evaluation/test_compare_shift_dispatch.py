"""Exercise exact ledger pairing and the sealed task guarantee."""

import json

import pytest

from competition.evaluation import compare_shift_dispatch as paired


@pytest.fixture
def runs(tmp_path):
    manifest_sha = "a" * 64
    receipt = dict.fromkeys(paired.RUN_PINS, "fixture")
    receipt.update(manifest_sha256=manifest_sha, split="sealed_run1", seeds=list(paired.SEEDS))
    cases, raw, base, candidate = [], [], [], []
    for decision in paired.CLASSES:
        for index in range(80):
            case_id = f"{decision}-{index}"
            cases.append({"case": {"case_id": case_id}, "decision_class": decision, "variant_group_id": case_id})
            for seed in paired.SEEDS:
                identity = {"case_id": case_id, "seed": seed}
                raw.append({**identity, "prompt": case_id, "prompt_sha256": case_id, "input_token_ids": [2]})
                base.append({**identity, "success": False})
                candidate.append({**identity, "success": index < 20})
    paths = []
    for name, scores in (("base", base), ("candidate", candidate)):
        path = tmp_path / name
        path.mkdir()
        paths.append(path)
        (path / "run.json").write_text(json.dumps(receipt))
        (path / "summary.json").write_text("{}")
        for filename, ledger in (("responses.jsonl", raw), ("scores.jsonl", scores)):
            (path / filename).write_text("".join(json.dumps(row) + "\n" for row in ledger))
    return {"split": "sealed_run1", "cases": cases, "independent_cluster_design": True}, manifest_sha, *paths


def test_pair_uses_frozen_task_bound_and_independence_flag(runs):
    result = paired.compare(*runs)
    assert result["task_verdict"] == "PASS"
    assert result["effective_clusters"] == 240
    assert result["observed_gain"] == 0.25
    assert result["lower_95"] == pytest.approx(0.09199862, abs=1e-8)
    runs[0]["independent_cluster_design"] = False
    assert paired.compare(*runs)["task_verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("fault", "expected"),
    [("missing", "incomplete ledger"), ("outage", "unscored request"), ("prompt", "inputs differ")],
)
def test_rejects_invalid_pairs(runs, fault, expected):
    path = runs[-1] / ("responses.jsonl" if fault == "prompt" else "scores.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if fault == "missing":
        rows.pop()
    elif fault == "outage":
        rows[0]["success"] = None
    else:
        rows[0]["input_token_ids"] = [3]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=expected):
        paired.compare(*runs)


def test_all_zero_is_inconclusive(runs):
    manifest, manifest_sha, base, _ = runs
    assert paired.compare(manifest, manifest_sha, base, base)["task_verdict"] == "INCONCLUSIVE"
