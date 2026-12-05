"""Exercise the proposed ShiftDispatch regression bootstrap at its planned sample sizes.

This is a design diagnostic, not a scorer and not evidence that the final model passes. It records how the
one-sided percentile bound behaves for degenerate, sparse and balanced paired differences. The simulation uses
three-valued item means (-1, 0, +1), which is a stress case within the actual three-seed mean's [-1, 1] range.
"""

from __future__ import annotations

import argparse
import json
from statistics import NormalDist

import numpy as np


SAMPLE_SIZES = (427, 541, 1000)
SCENARIOS = {
    "sparse_boundary": (0.000, 0.015),
    "balanced_boundary": (0.010, 0.025),
    "zero_net": (0.010, 0.010),
    "above_margin": (0.000, 0.020),
}


def wilson_interval(
    successes: int, trials: int, *, confidence: float
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a Monte Carlo proportion."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half_width = (
        z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def bootstrap_upper_from_counts(
    counts: np.ndarray, *, draws: int, quantile: float, rng: np.random.Generator
) -> float:
    """Return the upper percentile bound after resampling the empirical -1/0/+1 distribution."""
    n = int(counts.sum())
    resampled = rng.multinomial(n, counts / n, size=draws)
    means = (resampled[:, 2] - resampled[:, 0]) / n
    return float(np.quantile(means, quantile, method="higher"))


def run(args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    for n in SAMPLE_SIZES:
        zero_upper = bootstrap_upper_from_counts(
            np.array([0, n, 0]),
            draws=args.bootstrap_draws,
            quantile=args.quantile,
            rng=rng,
        )
        one_harm_upper = bootstrap_upper_from_counts(
            np.array([0, n - 1, 1]),
            draws=args.bootstrap_draws,
            quantile=args.quantile,
            rng=rng,
        )
        for name, (p_gain, p_harm) in SCENARIOS.items():
            truth = p_harm - p_gain
            covered = 0
            accepted = 0
            for _ in range(args.trials):
                counts = rng.multinomial(n, [p_gain, 1.0 - p_gain - p_harm, p_harm])
                observed = (counts[2] - counts[0]) / n
                upper = bootstrap_upper_from_counts(
                    counts, draws=args.bootstrap_draws, quantile=args.quantile, rng=rng
                )
                covered += upper + 1e-15 >= truth
                accepted += observed <= args.margin and upper <= args.margin
            rows.append(
                {
                    "n": n,
                    "scenario": name,
                    "true_net_loss": truth,
                    "coverage": covered / args.trials,
                    "coverage_wilson_99": wilson_interval(
                        covered, args.trials, confidence=0.99
                    ),
                    "acceptance_rate": accepted / args.trials,
                    "zero_difference_upper": zero_upper,
                    "one_harm_upper": one_harm_upper,
                }
            )
    return {
        "seed": args.seed,
        "trials": args.trials,
        "bootstrap_draws": args.bootstrap_draws,
        "quantile": args.quantile,
        "margin": args.margin,
        "rows": rows,
        "interpretation": (
            "Coverage below the requested per-category confidence or a degenerate empirical distribution keeps "
            "the statistical result inconclusive; it does not change the observed-loss result."
        ),
        "limitations": (
            "This screening diagnostic uses independent ternary item differences. It does not validate the required "
            "stratified cluster implementation, fractional three-seed means, unequal clusters or sampling weights."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--margin", type=float, default=0.015)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
