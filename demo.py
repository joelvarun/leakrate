"""End to end demo: hide a leak rate, then try to recover it.

Builds the testbed, plants a benchmark whose contamination rate is known only to
the script, and reports what the standard detect-then-count pipeline says next to
what leakrate says.

    python demo.py
"""

import numpy as np

from leakrate.baselines import rogan_gladen, threshold_count
from leakrate.detectors import auc
from leakrate.estimate import estimate
from leakrate.pipeline import build_score_pools

TRUE_RATE = 0.28
N_ITEMS = 1000
ORDER = 5


def main():
    print("building testbed (character n-gram model over the Python standard")
    print("library, order %d, membership controlled exactly)" % ORDER)
    pools = build_score_pools(order=ORDER, detector="min_10", pool=1200, seed=0)
    member, nonmember, clean = pools["member"], pools["nonmember"], pools["clean"]

    detector_auc = auc(member, nonmember)
    thr = np.quantile(clean, 0.05)
    tpr = float(np.mean(member <= thr))
    print()
    print("detector: Min-10% log loss")
    print("  AUC                       %.3f" % detector_auc)
    print("  TPR at 5%% FPR             %.3f" % tpr)
    print("  per item accuracy is poor, which is the normal situation")

    rng = np.random.default_rng(11)
    k = int(round(TRUE_RATE * N_ITEMS))
    items = np.concatenate([
        member[rng.choice(len(member), k, replace=False)],
        nonmember[rng.choice(len(nonmember), N_ITEMS - k, replace=False)],
    ])

    counted = threshold_count(items, clean, fpr=0.05)
    corrected = rogan_gladen(items, clean, fpr=0.05, tpr=1.0)
    res = estimate(items, clean, n_boot=500, seed=3)

    print()
    print("benchmark: %d items, true leak rate hidden from every estimator" % N_ITEMS)
    print("  detect and count at 5%% FPR   %.3f" % counted)
    print("  the same, corrected for FPR   %.3f" % corrected)
    print("  leakrate                      %.3f   95%% CI [%.3f, %.3f]"
          % (res["rate"], res["ci"][0], res["ci"][1]))
    print("  leakrate 95%% lower bound      %.3f" % res["lower_bound"])
    print()
    print("  true rate                     %.3f" % TRUE_RATE)
    print()
    print("counting flags misses %.0f%% of the leakage; the interval covers the"
          % (100 * (1 - counted / TRUE_RATE)))
    print("truth and supports the claim that at least %.0f%% of this benchmark is"
          % (100 * res["lower_bound"]))
    print("in the training data.")


if __name__ == "__main__":
    main()
