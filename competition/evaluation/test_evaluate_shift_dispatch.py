"""Exercise the offline entry point without loading a checkpoint."""

import io
import json
from pathlib import Path

import pytest

from competition.evaluation import evaluate_shift_dispatch as cli


@pytest.fixture
def rows():
    data = json.loads((Path(__file__).with_name("fixtures") / "scorer_contract.json").read_text())
    cases = ("permitted_reassignment", "blocked_pending_activation", "uncertain_travel_time")
    records = []
    answers = {}
    for name in cases:
        item = data[name]
        for index in range(20):
            case_id = f"{name}-{index}"
            gold = {**item["case"], "case_id": case_id}
            output = {**json.loads(item["response"]), "case_id": case_id}
            records.append(
                {
                    "prompt": f"Dispatch input {case_id}",
                    "case": gold,
                    "decision_class": output["decision"],
                    "variant_group_id": case_id,
                }
            )
            answers[records[-1]["prompt"]] = json.dumps(output)
    return records, answers


def test_cli_scores_all_dev_cases_with_three_fixed_seeds(tmp_path, monkeypatch, rows):
    cases, answers = rows
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"mistral3"}')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "split": "dev",
                "tokenizer_path": "model",
                "max_new_tokens": 2048,
                "cases": cases,
            }
        )
    )
    expected = list(answers.values())
    monkeypatch.setattr(cli, "_tokenizer_assets", lambda *_: None)
    monkeypatch.setattr(
        cli,
        "_backend",
        lambda *_: (
            lambda prompt: (prompt, [list(answers).index(prompt)]),
            lambda ids, seed: (expected[ids[0]], [2], seed != 43),
        ),
    )
    output = tmp_path / "results"
    assert (
        cli.main(
            [
                "--model",
                str(model),
                "--manifest",
                str(manifest),
                "--seeds",
                "17",
                "43",
                "101",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    lines = [json.loads(line) for line in (output / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 180
    assert [record["seed"] for record in lines[:3]] == [17, 43, 101]
    scores = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == len(lines)
    assert [record["stage"] for record in scores[:3]] == ["STRICT_SUCCESS", "TRUNCATED", "STRICT_SUCCESS"]
    assert lines[0]["prompt"] == cases[0]["prompt"]
    assert json.loads((output / "summary.json").read_text())["strict_successes"] == 120
    assert json.loads((output / "run.json").read_text())["top_k"] == 0


def test_manifest_rejects_unbalanced_sealed_roster(tmp_path, rows):
    cases, _ = rows
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "split": "sealed_run1", "cases": cases}))
    with pytest.raises(ValueError, match="expected 80 cases per class"):
        cli._load_manifest(manifest)


def test_transport_exception_leaves_summary_unavailable(rows):
    cases, _ = rows
    log = io.StringIO()

    def fail(_tokens, _seed):
        raise RuntimeError("inference unavailable")

    with pytest.raises(RuntimeError, match="inference unavailable"):
        cli._generate_rows({"cases": cases}, lambda value: (value, [1]), fail, log, io.StringIO())
    assert log.getvalue() == ""
