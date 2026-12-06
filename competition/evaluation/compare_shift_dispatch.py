"""Compare complete base and candidate ledgers using the ShiftDispatch task bound."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from competition.evaluation.evaluate_shift_dispatch import CLASSES, SEEDS, load_manifest
from competition.evaluation.validate_task_bound import CASES, task_decision

RUN_PINS = (
    "manifest_sha256",
    "split",
    "tokenizer_revision",
    "tokenizer_sha256",
    "chat_template_sha256",
    "system_message_sha256",
    "evaluator_sha256",
    "scorer_sha256",
    "output_schema_sha256",
    "seeds",
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
)


def _read_ledger(path, expected):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["case_id"], row["seed"]
            if type(row["seed"]) is not int or key in rows or key not in expected:
                raise ValueError(f"unexpected or duplicate case and seed in {path.name}: {key}")
            rows[key] = row
    if rows.keys() != expected:
        raise ValueError(f"incomplete ledger: {path}")
    return rows


def _read_run(directory, expected, manifest_sha, split):
    receipt = json.loads((directory / "run.json").read_bytes())
    if receipt["manifest_sha256"] != manifest_sha or receipt["split"] != split or receipt["seeds"] != list(SEEDS):
        raise ValueError(f"run receipt differs from the supplied manifest or seed set: {directory}")
    if not (directory / "summary.json").is_file():
        raise ValueError(f"run did not complete: {directory}")
    scored = _read_ledger(directory / "scores.jsonl", expected)
    if any(type(row["success"]) is not bool for row in scored.values()):
        raise ValueError(f"run contains an unscored request: {directory}")
    raw = _read_ledger(directory / "responses.jsonl", expected)
    return receipt, raw, scored


def compare(manifest, manifest_sha, base_dir, candidate_dir):
    """Evaluate the task criterion on an exact paired sealed roster."""
    if manifest["split"] not in {"sealed_run1", "sealed_run2"}:
        raise ValueError("the task bound requires a sealed 240-case roster")
    rows = manifest["cases"]
    expected = {(row["case"]["case_id"], seed) for row in rows for seed in SEEDS}
    base_receipt, base_raw, base_scores = _read_run(base_dir, expected, manifest_sha, manifest["split"])
    candidate_receipt, candidate_raw, candidate_scores = _read_run(
        candidate_dir, expected, manifest_sha, manifest["split"]
    )
    if any(base_receipt[key] != candidate_receipt[key] for key in RUN_PINS):
        raise ValueError("base and candidate evaluation settings differ")

    ticks = Counter()
    all_zero = True
    for row in rows:
        delta = 0
        for seed in SEEDS:
            key = row["case"]["case_id"], seed
            before, after = base_raw[key], candidate_raw[key]
            if any(before[field] != after[field] for field in ("prompt", "prompt_sha256", "input_token_ids")):
                raise ValueError(f"base and candidate inputs differ: {key}")
            delta += int(candidate_scores[key]["success"]) - int(base_scores[key]["success"])
        all_zero &= delta == 0
        ticks[row["decision_class"]] += delta

    family_sizes = Counter(row["variant_group_id"] for row in rows)
    squared_sizes = sum(size * size for size in family_sizes.values())
    effective = CASES**2 / squared_sizes
    lower, passed, failed = task_decision(
        np.array([[ticks[decision] for decision in CLASSES]], dtype=int), np.array([all_zero]), effective
    )
    independent = manifest.get("independent_cluster_design") is True
    if failed[0]:
        verdict = "FAIL"
    elif passed[0] and independent and 60 * squared_sizes <= CASES**2:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "task_verdict": verdict,
        "split": manifest["split"],
        "manifest_sha256": manifest_sha,
        "independent_cluster_design": independent,
        "effective_clusters": effective,
        "observed_gain": sum(ticks.values()) / (len(SEEDS) * CASES),
        "lower_95": float(lower[0]) if independent else None,
        "all_item_gains_zero": all_zero,
        "net_successes_by_class": {decision: ticks[decision] for decision in CLASSES},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--base-results", required=True, type=Path)
    parser.add_argument("--candidate-results", required=True, type=Path)
    args = parser.parse_args(argv)
    manifest, manifest_sha = load_manifest(args.manifest)
    result = compare(manifest, manifest_sha, args.base_results, args.candidate_results)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
