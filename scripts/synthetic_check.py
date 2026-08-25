"""Why the parametric mixture is not the shipped estimator.

Fitting a shifted normal component against the known null is the obvious
parametric upgrade, and it is worth knowing that it does not pay even when its
assumptions hold exactly. This script measures it on data drawn from its own
model. The real testbed sweep in docs/metrics.json measures what happens when
the assumption is false, which is the situation you are actually in.

    python scripts/synthetic_check.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leakrate.alternatives import shift_mixture
from leakrate.estimate import calibrate, leak_rate

RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
DELTA = 1.35
N_ITEMS = 1000
N_CLEAN = 1200
REPS = 120


def main():
    rng = np.random.default_rng(0)
    print("well specified data: leaked items are exactly N(-%.2f, 1) on the" % DELTA)
    print("calibrated scale, %d items, %d clean reference documents, %d reps"
          % (N_ITEMS, N_CLEAN, REPS))
    print()
    print("%8s %14s %14s" % ("true", "leakrate rmse", "mixture rmse"))
    ours, mix = [], []
    for rate in RATES:
        k = int(round(rate * N_ITEMS))
        a, b = [], []
        for _ in range(REPS):
            clean = rng.normal(0, 1, N_CLEAN)
            items = np.concatenate([rng.normal(-DELTA, 1.0, k),
                                    rng.normal(0, 1, N_ITEMS - k)])
            a.append(float(leak_rate(calibrate(items, clean))))
            b.append(shift_mixture(items, clean)[0])
        ra = float(np.sqrt(np.mean((np.array(a) - rate) ** 2)))
        rb = float(np.sqrt(np.mean((np.array(b) - rate) ** 2)))
        ours.append(ra)
        mix.append(rb)
        print("%8.2f %14.4f %14.4f" % (rate, ra, rb))
    print()
    print("mean rmse: leakrate %.4f, shifted mixture %.4f" %
          (np.mean(ours), np.mean(mix)))
    print()
    print("the mixture only draws level at the high rates, where the effect size")
    print("is separable from the proportion. At low rates the likelihood has a")
    print("flat ridge trading one against the other and the fit wanders along it.")
    print("On the real testbed, where the shape assumption is false, it is worse")
    print("everywhere: see shift_mixture in docs/metrics.json.")


if __name__ == "__main__":
    main()
