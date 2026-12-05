"""Validate the one-sided ShiftDispatch task bound on synthetic paired seed scores."""

import sys

import numpy as np

TRIALS = 50_000
SEED = 20261206
CASES = 240
TARGET = 0.075


def task_decision(class_ticks, all_zero, effective_clusters):
    # Each tick is one net strict success across the three paired seeds.
    total = class_ticks.sum(axis=1)
    observed = total / (3 * CASES)
    lower = np.maximum(-1, observed - np.sqrt(2 * np.log(20) / effective_clusters))
    veto = (class_ticks < -2).any(axis=1)  # -3/240 breaches the 1 pp class ceiling.
    fail = veto | (~all_zero & (total < 54))
    passed = ~fail & ~all_zero & (effective_clusters >= 60) & (lower >= TARGET)
    return lower, passed, fail


def main():
    rng = np.random.Generator(np.random.PCG64(SEED))
    identity = np.eye(3, dtype=int)
    # Entries are (independent clusters, class membership counts per cluster).
    designs = {
        "single": [(80, row) for row in identity],
        "unequal_cross": [(40, np.ones(3, dtype=int))] + [(10, 4 * row) for row in identity],
    }
    min_coverage = 1.0
    max_se = 0.0
    sys.stdout.write("design truth n_eff coverage mc_se pass fail inconclusive\n")
    for name, groups in designs.items():
        assert np.array_equal(sum(count * row for count, row in groups), [80, 80, 80])
        effective = CASES**2 / sum(count * row.sum() ** 2 for count, row in groups)
        for truth in (0.070, 0.075, 0.080, 0.400):
            ticks = np.zeros((TRIALS, 3), dtype=int)
            all_zero = np.ones(TRIALS, dtype=bool)
            for count, row in groups:
                # Whole families share outcomes. Stratum offsets have weighted mean zero.
                mean = truth + np.average([-0.04, 0, 0.04], weights=row)
                # A gain changes all three seeds; a harm changes just one.
                p_gain = mean + 0.06
                counts = rng.multinomial(count, [p_gain, 0.18, 0.82 - p_gain], size=TRIALS)
                ticks += (3 * counts[:, 0] - counts[:, 1])[:, None] * row
                all_zero &= counts[:, 2] == count
            lower, passed, failed = task_decision(ticks, all_zero, effective)
            coverage = np.mean(lower <= truth)
            se = np.sqrt(coverage * (1 - coverage) / TRIALS)
            min_coverage = min(min_coverage, coverage)
            max_se = max(max_se, se)
            sys.stdout.write(
                f"{name} {truth:.3f} {effective:.3f} {coverage:.5f} {se:.8f} "
                f"{passed.mean():.5f} {failed.mean():.5f} {(~(passed | failed)).mean():.5f}\n"
            )
    # Equal totals can hide offsetting item deltas. Only item-wise ties get the override.
    ticks = np.array([[0, 0, 0], [0, 0, 0], [-3, 180, 180], [-2, 180, 180], [18, 18, 18]])
    _, passed, failed = task_decision(ticks, np.array([True, False, False, False, False]), 60)
    assert passed.tolist() == [False, False, False, True, False]
    assert failed.tolist() == [False, True, True, False, False]
    assert not task_decision(ticks[3:4], np.array([False]), 59)[1].any()
    sys.stdout.write(f"min_coverage={min_coverage:.5f} max_se={max_se:.8f}\n")


if __name__ == "__main__":
    main()
