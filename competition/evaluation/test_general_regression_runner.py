"""Exercise the local evaluator and the paired decision rules without model inference."""

import io
import json

import pytest

from competition.evaluation import compare_general_regression as paired
from competition.evaluation import evaluate_general_regression as runner


def _sample(size, category="arithmetic"):
    return [
        {
            "stable_id": str(index),
            "category": category,
            "cluster_id": str(index),
            "prompt": f"Return an answer for item {index}.",
            "gold": {"answer": "1"},
        }
        for index in range(size)
    ]


def _scores(rows, value):
    return {(row["stable_id"], seed): value for row in rows for seed in runner.SEEDS}


def test_exact_observed_veto_boundary_and_override():
    rows = _sample(100)
    base, trained = _scores(rows, True), _scores(rows, True)
    output = paired.category_bound(rows, base, trained, independent=True)
    assert output["all_item_means_zero"]
    assert output["verdict"] == "INCONCLUSIVE"
    for index in range(3):
        trained[str(index), 17] = False
    result = paired.category_bound(rows, base, trained, independent=True)
    assert result["observed_loss_exact"] == "1/100"
    assert result["verdict"] != "FAIL"
    trained["3", 17] = False
    assert paired.category_bound(rows, base, trained, independent=True)["verdict"] == "FAIL"


def test_item_mean_ties_preserve_any_seed_harm():
    rows = _sample(427)
    base, trained = _scores(rows, True), _scores(rows, True)
    base["0", 17] = False
    trained["0", 43] = False
    result = paired.category_bound(rows, base, trained, independent=True)
    assert result["e_at_margin"] >= 100
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["any_seed_harmful_items"] == 1
    assert result["any_seed_harmful_cp99_upper_descriptive"] > 1 / 427


def test_nonzero_gains_pass_only_with_independence():
    rows = _sample(427)
    base, trained = _scores(rows, False), _scores(rows, True)
    result = paired.category_bound(rows, base, trained, independent=True)
    assert result["verdict"] == "PASS"
    assert result["upper_99"] < 0.015
    assert paired.category_bound(rows, base, trained, independent=False)["verdict"] == "INCONCLUSIVE"


def test_reading_mass_uses_strata_then_cross_stratum_cluster():
    rows = _sample(3, "reading")
    for row, stratum, family in zip(rows, ("yes", "yes", "no"), ("a", "b", "a"), strict=True):
        row["stratum"], row["cluster_id"] = stratum, family
    base, trained = _scores(rows, True), _scores(rows, True)
    trained["0", 17] = False
    trained["2", 17] = False
    result = paired.category_bound(rows, base, trained, independent=True)
    assert result["clusters"] == 2
    assert result["observed_loss_exact"] == "1/4"


def test_generation_logs_each_seed_before_scoring(monkeypatch):
    raw_log, scored_log = io.StringIO(), io.StringIO()
    seen = []

    def generate(_, seed):
        seen.append(seed)
        if seed == 17:
            raise runner.ConfirmedModelTimeout
        return "FINAL: 1", [3, 2], seed == 101

    def score(category, row, raw, **options):
        assert json.loads(raw_log.getvalue().splitlines()[-1])["raw_response"] == raw
        return True

    monkeypatch.setattr(runner, "score_case", score)
    result = runner.evaluate_rows(
        _sample(1), lambda text: (text, [1]), generate, raw_log, scored_log, ifeval_runner=None, coding_runner=None
    )
    assert seen == [17, 43, 101]
    assert result["arithmetic"]["stages"] == {"MATCH": 1, "MODEL_TIMEOUT": 1, "TRUNCATED": 1}


def test_infrastructure_failure_is_not_a_model_score():
    raw_log, scored_log = io.StringIO(), io.StringIO()

    def outage(*_):
        raise OSError("transport stopped")

    with pytest.raises(OSError, match="transport stopped"):
        runner.evaluate_rows(
            _sample(1), lambda text: (text, [1]), outage, raw_log, scored_log, ifeval_runner=None, coding_runner=None
        )
    assert json.loads(raw_log.getvalue())["request_outcome"] == "INFRASTRUCTURE_FAILURE"
    assert json.loads(scored_log.getvalue())["success"] is None


def test_malformed_or_unbalanced_manifests_are_rejected(tmp_path):
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"schema_version": 1, "split": "dev", "items": _sample(49)}))
    with pytest.raises(ValueError, match="counts"):
        runner.load_manifest(path)


def test_pairing_refuses_unscored_and_prompt_drift(tmp_path, monkeypatch):
    expected_counts = dict.fromkeys(runner.CATEGORIES, 1)
    rows = [dict(_sample(1, name)[0], stable_id=name) for name in expected_counts]
    for row in rows:
        row["stratum"] = "one"
    manifest = {"split": "final", "items": rows}
    keys = [(row["stable_id"], seed) for row in rows for seed in runner.SEEDS]
    paths = [tmp_path / "base", tmp_path / "trained"]
    for path in paths:
        path.mkdir()
        (path / "run.json").write_text(json.dumps({"protocol": {"manifest_sha256": "a", "seeds": list(runner.SEEDS)}}))
        (path / "summary.json").write_text("{}")
    raws = [
        {"stable_id": key, "seed": seed, "prompt": key, "prompt_sha256": "x", "input_token_ids": [1]}
        for key, seed in keys
    ]
    scored = [{"stable_id": key, "seed": seed, "success": False} for key, seed in keys]
    for path in paths:
        (path / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in raws))
        (path / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored))
    assert paired.compare(manifest, "a", *paths)["verdict"] == "INCONCLUSIVE"
    raws[0]["input_token_ids"] = [2]
    (paths[1] / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in raws))
    with pytest.raises(ValueError, match="rendered prompt differs"):
        paired.compare(manifest, "a", *paths)
    scored[0]["success"] = None
    (paths[1] / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored))
    with pytest.raises(ValueError, match="unscored"):
        paired.compare(manifest, "a", *paths)
