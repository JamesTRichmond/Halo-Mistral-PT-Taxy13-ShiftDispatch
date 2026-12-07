"""Stress-test the fixed-weight paired cluster bound using synthetic outcomes only."""

import sys

import numpy as np

CERTIFICATION_MARGIN = 0.015
LOG_E_THRESHOLD = np.log(100.0)


def cluster_log_factors(means, weights, max_weight, margin):
    """Compute the frozen fixed-weight log e-factors for independent clusters."""
    return np.log1p(0.90 * weights / max_weight * (margin - means) / (1 - margin))


def main():
    rng = np.random.Generator(np.random.PCG64(20261205))
    trials = 50000
    margin = CERTIFICATION_MARGIN
    min_coverage = 1.0
    max_se = 0.0
    sys.stdout.write("n scenario grouped coverage se pass fail inconclusive\n")
    for n in (427, 541, 1000):
        for name, gain, harm, scale in (
            ("zero", 0, 0, 1),
            ("gain_only", 0.02, 0, 1),
            ("passing", 0.04, 0.005, 1),
            ("near", 0.005, 0.019, 1),
            ("boundary", 0.005, 0.020, 1),
            ("failing", 0.005, 0.045, 1),
            ("fractional", 0.015, 0.060, 1 / 3),
        ):
            truth = (harm - gain) * scale
            for grouped in (False, True):
                # Two fixed-weight strata. In stratum two, pair related items perfectly.
                groups = [(n, 1 / n)] if not grouped else [(n // 2, 0.5 / (n // 2))]
                if grouped:
                    size = n - n // 2
                    groups.append((size // 2, 1 / size))
                    if size % 2:
                        groups.append((1, 0.5 / size))
                maxw = max(w for _, w in groups)
                all_zero = np.ones(trials, dtype=bool)
                observed = np.zeros(trials)
                logs = {m: np.zeros(trials) for m in (truth, margin)}
                for count, weight in groups:
                    counts = rng.multinomial(count, [gain, 1 - gain - harm, harm], size=trials)
                    all_zero &= counts[:, 1] == count
                    x = np.array([-scale, 0, scale])
                    observed += weight * scale * (counts[:, 2] - counts[:, 0])
                    for m, values in logs.items():
                        values += (counts * cluster_log_factors(x, weight, maxw, m)).sum(axis=1)
                coverage = np.mean(logs[truth] < LOG_E_THRESHOLD)
                # Remove floating-point noise at exact equality on this discrete simulation grid.
                veto = np.round(observed, 15) > 0.010
                passed = ~veto & ~all_zero & (logs[margin] >= LOG_E_THRESHOLD)
                inconclusive = ~(passed | veto)
                se = np.sqrt(coverage * (1 - coverage) / trials)
                min_coverage = min(min_coverage, coverage)
                max_se = max(max_se, se)
                sys.stdout.write(
                    f"{n} {name} {int(grouped)} {coverage:.5f} {se:.8f} "
                    f"{passed.mean():.5f} {veto.mean():.5f} {inconclusive.mean():.5f}\n"
                )
    sys.stdout.write(f"min_coverage={min_coverage:.5f} max_se={max_se:.8f}\n")


if __name__ == "__main__":
    main()
