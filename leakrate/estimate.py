"""Estimate what fraction of a benchmark leaked into training, with an interval.

The inputs are membership scores for the benchmark items and scores for
reference documents known to be clean. In practice the clean reference is data
published after the model cutoff. No known contaminated examples are needed,
which matters: nobody has any, since that is the thing under dispute. Every
method here uses only the clean side.

Two steps.

Calibration. The probability integral transform against the clean reference
gives u in (0, 1) for each item. For a clean item u is uniform by construction,
whatever shape the raw detector scores had; for a leaked item it is pushed
toward 0. This is what makes scores from different detectors, different models
and different document lengths comparable, and it is what turns an arbitrary
score into an exact null.

Estimation. Under the mixture u ~ (1 - pi) Uniform(0, 1) + pi G, with G the
unknown distribution of leaked items, the count above a cut lambda satisfies

    P(u > lambda) = (1 - pi) (1 - lambda) + pi (1 - G(lambda))

Dropping the last term gives the Storey estimator of the null proportion, and
one minus it is the leak rate. The dropped term is non negative, so the estimate
is conservative: it understates leakage rather than inventing it, which is the
direction in which an evaluator can actually defend a claim.

Every item feeds into that count, not just the ones past a detection threshold,
which is why the estimate stays accurate under a detector far too weak to
classify any single item correctly.
"""

import numpy as np

_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]

DEFAULT_LAMBDA = 0.5


def norm_ppf(p):
    """Inverse standard normal CDF, the Acklam rational approximation."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    out = np.zeros_like(p)
    q = np.sqrt(-2 * np.log(np.where(lo, p, 0.5)))
    out = np.where(lo, (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5]) /
                   ((((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q+1), out)
    q = np.sqrt(-2 * np.log(np.where(hi, 1 - p, 0.5)))
    out = np.where(hi, -(((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5]) /
                   ((((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q+1), out)
    q = np.where(mid, p, 0.5) - 0.5
    r = q * q
    return np.where(mid, (((((_A[0]*r+_A[1])*r+_A[2])*r+_A[3])*r+_A[4])*r+_A[5])*q /
                    (((((_B[0]*r+_B[1])*r+_B[2])*r+_B[3])*r+_B[4])*r+1), out)


def calibrate(item_scores, clean_scores):
    """Probability integral transform of item scores against the clean pool.

    A lower detector score means more member like, so u near 0 is the leaked
    end. The half offset keeps u strictly inside (0, 1) at the extreme ranks.
    """
    ref = np.sort(np.asarray(clean_scores, dtype=np.float64))
    below = np.searchsorted(ref, np.asarray(item_scores, dtype=np.float64),
                            side="right")
    return (below + 0.5) / (len(ref) + 1.0)


def pit(item_scores, clean_scores):
    """Calibrated scores on a standard normal scale, for plots and for the
    shifted mixture in leakrate.alternatives."""
    return norm_ppf(calibrate(item_scores, clean_scores))


def leak_rate(u, lam=DEFAULT_LAMBDA):
    """Point estimate of the leaked fraction from calibrated scores."""
    u = np.asarray(u, dtype=np.float64)
    pi0 = np.mean(u > lam, axis=-1) / (1.0 - lam)
    return np.clip(1.0 - pi0, 0.0, 1.0)


def estimate(item_scores, clean_scores, lam=DEFAULT_LAMBDA, n_boot=400,
             alpha=0.05, seed=0):
    """Leak rate with a percentile bootstrap interval.

    The bootstrap resamples the clean reference as well as the benchmark, so the
    interval carries the uncertainty of the null itself. With a small reference
    pool that term dominates, and an interval that ignored it would be narrow
    for the wrong reason.
    """
    item_scores = np.asarray(item_scores, dtype=np.float64)
    clean_scores = np.asarray(clean_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    m, n_c = len(item_scores), len(clean_scores)

    point = float(leak_rate(calibrate(item_scores, clean_scores), lam))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        clean_b = clean_scores[rng.integers(0, n_c, n_c)]
        items_b = item_scores[rng.integers(0, m, m)]
        boot[b] = leak_rate(calibrate(items_b, clean_b), lam)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "rate": point,
        "ci": (float(lo), float(hi)),
        "lower_bound": float(np.quantile(boot, alpha)),
        "n_items": m,
        "n_clean": n_c,
        "lambda": lam,
        "boot": boot,
    }
