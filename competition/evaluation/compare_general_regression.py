"""Apply the frozen paired general-regression rules to complete local ledgers."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from competition.evaluation.evaluate_general_regression import CATEGORIES, SEEDS, load_manifest
from competition.evaluation.validate_cluster_bound import (
    CERTIFICATION_MARGIN,
    LOG_E_THRESHOLD,
    cluster_log_factors,
)

OBSERVED_VETO = Fraction(1, 100)


def _cp_upper(harmful, size):
    if harmful == size:
        return 1.0
    if not harmful:
        return -math.expm1(math.log(0.01) / size)
    choose = [math.lgamma(size + 1) - math.lgamma(k + 1) - math.lgamma(size - k + 1) for k in range(harmful + 1)]
    lo, hi = harmful / size, 1.0
    for _ in range(55):
        middle = (lo + hi) / 2
        if middle in (lo, hi):
            break
        cdf = math.fsum(
            math.exp(term + k * math.log(middle) + (size - k) * math.log1p(-middle)) for k, term in enumerate(choose)
        )
        if cdf > 0.01:
            lo = middle
        else:
            hi = middle
    return hi


def _upper_endpoint(means, weights):
    lo, hi = -1.0, 1.0
    max_weight = max(weights)
    for _ in range(55):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        evidence = cluster_log_factors(means, weights, max_weight, mid).sum()
        if evidence >= LOG_E_THRESHOLD:
            hi = mid
        else:
            lo = mid
    return hi


def category_bound(rows, base, candidate, *, independent):
    """Aggregate item means, fixed stratum masses, and cross-stratum clusters."""
    category = rows[0]["category"]
    stratified = category in {"reading", "structured_extraction"}
    counts = Counter(row["stratum"] if stratified else "" for row in rows)
    cluster_masses = defaultdict(Fraction)
    cluster_loss = defaultdict(Fraction)
    all_zero = True
    harmful = 0
    for row in rows:
        item_id = row["stable_id"]
        changes = [int(base[item_id, seed]) - int(candidate[item_id, seed]) for seed in SEEDS]
        mean = Fraction(sum(changes), len(SEEDS))
        harmful += any(change > 0 for change in changes)
        all_zero &= mean == 0
        mass = Fraction(1, len(counts) * counts[row["stratum"] if stratified else ""])
        cluster = row["cluster_id"]
        cluster_masses[cluster] += mass
        cluster_loss[cluster] += mass * mean

    observed = sum(cluster_loss.values(), Fraction())
    weights = np.array([float(mass) for mass in cluster_masses.values()])
    means = np.array([float(cluster_loss[key] / mass) for key, mass in cluster_masses.items()])
    log_e = float(cluster_log_factors(means, weights, max(weights), CERTIFICATION_MARGIN).sum())
    if observed > OBSERVED_VETO:
        verdict = "FAIL"
    elif all_zero or not independent or log_e < LOG_E_THRESHOLD:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "items": len(rows),
        "clusters": len(weights),
        "observed_loss": float(observed),
        "observed_loss_exact": str(observed),
        "all_item_means_zero": all_zero,
        "independent_cluster_design": independent,
        "log_e_at_margin": log_e,
        "e_at_margin": math.exp(log_e) if log_e < 709 else None,
        "upper_99": _upper_endpoint(means, weights) if independent else None,
        "any_seed_harmful_items": harmful,
        "any_seed_harmful_cp99_upper_descriptive": _cp_upper(harmful, len(rows)),
    }


def _read_ledger(path, expected):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            key = row["stable_id"], row["seed"]
            if type(row["seed"]) is not int or key not in expected or key in rows:
                raise ValueError(f"unexpected or duplicate item/seed: {key!r}")
            rows[key] = row
    if rows.keys() != expected:
        raise ValueError(f"incomplete paired evidence in {path}")
    return rows


def _run(path, expected, manifest_digest):
    if not (path / "summary.json").is_file():
        raise ValueError(f"regression run is incomplete: {path}")
    receipt = json.loads((path / "run.json").read_bytes())
    protocol = receipt["protocol"]
    if protocol["manifest_sha256"] != manifest_digest or protocol["seeds"] != list(SEEDS):
        raise ValueError("ledger does not use the frozen manifest/seed set")
    prompts = _read_ledger(path / "responses.jsonl", expected)
    scores = _read_ledger(path / "scores.jsonl", expected)
    if any(type(row["success"]) is not bool for row in scores.values()):
        raise ValueError("paired ledger contains an unscored request")
    return protocol, prompts, {key: row["success"] for key, row in scores.items()}


def compare(manifest, digest, base_path, candidate_path):
    if manifest["split"] != "final":
        raise ValueError("the 50-item probes cannot certify general regression")
    expected = {(row["stable_id"], seed) for row in manifest["items"] for seed in SEEDS}
    left, left_prompts, base = _run(base_path, expected, digest)
    right, right_prompts, trained = _run(candidate_path, expected, digest)
    if left != right:
        raise ValueError("base and trained evaluator protocols differ")
    for key in expected:
        if any(
            left_prompts[key][field] != right_prompts[key][field]
            for field in ("prompt", "prompt_sha256", "input_token_ids")
        ):
            raise ValueError(f"rendered prompt differs for item/seed {key!r}")
    design = manifest.get("independent_cluster_design", {})
    reports = {
        key: category_bound(
            [row for row in manifest["items"] if row["category"] == key],
            base,
            trained,
            independent=design.get(key) is True,
        )
        for key in CATEGORIES
    }
    verdicts = {report["verdict"] for report in reports.values()}
    verdict = "FAIL" if "FAIL" in verdicts else ("PASS" if verdicts == {"PASS"} else "INCONCLUSIVE")
    return {"manifest_sha256": digest, "verdict": verdict, "categories": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest, digest = load_manifest(args.manifest)
    result = compare(manifest, digest, args.base_results, args.candidate_results)
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
