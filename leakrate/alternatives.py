"""Estimators that were tried and did not survive measurement.

They are kept because the study script reports them, and because each one is
the obvious next thing to reach for. The numbers that rule them out are in the
README and in docs/metrics.json.
"""

import numpy as np

from .estimate import calibrate, leak_rate, pit

LAMBDA_GRID = np.arange(0.20, 0.91, 0.05)


def pi0_curve(u, lams=LAMBDA_GRID):
    return np.clip(np.mean(u[:, None] > lams[None, :], axis=0) / (1.0 - lams), 0, 1)


def bootstrap_lambda(u, lams=LAMBDA_GRID, n_boot=100, seed=0):
    """Storey bootstrap choice of lambda, which targets the minimum of the pi0
    curve. In this setting the minimum sits well below the truth, so the
    procedure pushes lambda high and the estimate overshoots."""
    rng = np.random.default_rng(seed)
    curve = pi0_curve(u, lams)
    target = curve.min()
    idx = rng.integers(0, len(u), (n_boot, len(u)))
    ub = u[idx]
    cb = np.clip((ub[:, :, None] > lams[None, None, :]).mean(1) / (1.0 - lams), 0, 1)
    j = int(np.argmin(((cb - target) ** 2).mean(0)))
    return float(np.clip(1.0 - curve[j], 0, 1)), float(lams[j])


def cubic_extrapolation(u, lams=LAMBDA_GRID):
    """Fit the pi0 curve in lambda and read it off at lambda = 1, the smoothing
    trick from the q value literature. Excellent when the detector is strong,
    badly biased when it is weak, because the extrapolation runs further than
    the data supports."""
    curve = pi0_curve(u, lams)
    coef = np.polyfit(lams, curve, 3)
    return float(np.clip(1.0 - np.clip(np.polyval(coef, 1.0), 0, 1), 0, 1))


def shift_mixture(item_scores, clean_scores, pi_grid=None, delta_grid=None):
    """Maximum likelihood for z ~ (1 - pi) N(0, 1) + pi N(-delta, 1) on the
    calibrated normal scale, profiled over delta on a grid.

    This is the parametric version of the same idea and it looks stronger: it
    uses the whole shape of the distribution and it comes with a likelihood
    ratio interval. Measured, it is not. Even on data generated from its own
    assumptions it only draws level once the leak rate is high, because at low
    rates the proportion and the effect size are not separable and the
    likelihood has a long flat ridge trading one against the other. On the real
    testbed it overestimates at every rate, by 0.22 to 0.31, because leaked
    documents are not a clean location shift: a few are memorised strongly and
    most barely at all, and one normal component pays for that spread by
    claiming more items at a smaller shift.
    """
    pi_grid = np.linspace(0, 1, 101) if pi_grid is None else pi_grid
    delta_grid = np.linspace(0, 3, 61) if delta_grid is None else delta_grid
    z = pit(item_scores, clean_scores)
    f0 = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    prof = np.full(len(pi_grid), -np.inf)
    for d in delta_grid:
        t = z + d
        f1 = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
        for j, p in enumerate(pi_grid):
            ll = np.log(np.maximum((1 - p) * f0 + p * f1, 1e-300)).sum()
            if ll > prof[j]:
                prof[j] = ll
    best = int(np.argmax(prof))
    inside = np.flatnonzero(prof >= prof[best] - 3.841458820694124 / 2.0)
    return float(pi_grid[best]), (float(pi_grid[inside[0]]), float(pi_grid[inside[-1]]))


def fixed_lambda(item_scores, clean_scores, lam):
    return float(leak_rate(calibrate(item_scores, clean_scores), lam))
