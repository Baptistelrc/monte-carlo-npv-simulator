"""Monte Carlo convergence: how the estimate of the mean NPV settles as n grows.

The scenarios are taken in the order they were drawn. For the first n of
them: running mean, and its 95 % Monte Carlo margin 1.96 x SD / sqrt(n)
(SD with ddof = 1, like the rest of the tool). The margin shrinks like
1 / sqrt(n): 100 times more scenarios make it about 10 times narrower.
"""

import numpy as np

from montecarlo.stats import Z_95

START = 100  # smallest n shown
FRAMES = 40  # about 40 animation frames
LINE_POINTS = 400  # points of the running mean line
BINS = 40  # histogram bins


def running_mean_and_margin(npvs):
    """Mean and 95 % margin of the first n draws, for every n from 1 to N.

    Computed with cumulative sums of (draw - shift): subtracting a constant
    does not change the result but avoids rounding errors on large sums.
    The margin is undefined (nan) for n = 1.
    """
    values = np.asarray(npvs, dtype=float)
    shift = values.mean()
    gaps = values - shift
    n = np.arange(1, len(values) + 1)
    sum_gaps = np.cumsum(gaps)
    sum_squares = np.cumsum(gaps**2)
    mean = shift + sum_gaps / n
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = (sum_squares - sum_gaps**2 / n) / (n - 1)  # ddof = 1
    margin = Z_95 * np.sqrt(np.maximum(variance, 0) / n)
    return mean, margin


def log_grid(n_total, points, start=START):
    """About `points` sample sizes from `start` to n_total, evenly spaced in log."""
    start = min(start, n_total)
    return np.unique(np.round(np.geomspace(start, n_total, points)).astype(int))


def histogram_edges(npvs, bins=BINS):
    """Fixed bin edges, from the lowest to the highest NPV of the whole simulation."""
    low, high = float(np.min(npvs)), float(np.max(npvs))
    if low == high:  # every input constant: one value, one band around it
        low, high = low - max(abs(low), 1.0) / 20, high + max(abs(high), 1.0) / 20
    return np.linspace(low, high, bins + 1)


def density(npvs, edges):
    """Histogram as a density: count / (n x bin width), so that its area is 1."""
    counts, _ = np.histogram(npvs, bins=edges)
    return counts / (len(npvs) * np.diff(edges))


def same_configuration(scenario, reference):
    """True if the scenario has exactly the inputs and parameters of the reference."""
    keys = ("inputs", "capacity", "investment", "discount_rate", "years")

    def rho(s):
        return s.get("correlations", {}).get(("price", "demand"), 0.0)

    return all(scenario.get(k) == reference.get(k) for k in keys) and rho(scenario) == rho(reference)


def documented_exact_mean(scenario, lessons):
    """Exact (analytical) mean NPV documented for this configuration, or None.

    A lesson documents one with an EXACT_MEAN_NPV constant (lessons 2 and 3);
    it applies only if the scenario is that lesson, unmodified.
    """
    for lesson in lessons:
        exact = getattr(lesson, "EXACT_MEAN_NPV", None)
        if exact is not None and same_configuration(scenario, lesson.SCENARIO):
            return exact
    return None
