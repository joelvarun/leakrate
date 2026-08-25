"""Sweep known leak rates through every estimator and score them against truth.

The testbed controls membership exactly, so every number here is measured
against the real answer rather than against a proxy or a bigger sample.

Results are averaged over several independent testbed splits. A single split
fixes one particular clean reference pool, and the finite size of that pool puts
a floor on how well any of these methods can do; averaging over splits separates
that floor from the bias of the estimators.
"""

import json

import numpy as np

from .alternatives import (bootstrap_lambda, cubic_extrapolation, fixed_lambda,
                           shift_mixture)
from .baselines import rogan_gladen, threshold_count
from .detectors import auc
from .estimate import calibrate, estimate, leak_rate
from .pipeline import build_score_pools

RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
METHODS = ("threshold_count", "rogan_gladen", "oracle_count", "shift_mixture",
           "cubic", "boot_lambda", "leakrate")


def _true_tpr(member_scores, clean_scores, fpr):
    """TPR at the operating threshold, measured on the full member pool. Not
    available outside a testbed: it needs documents known to be contaminated."""
    thr = np.quantile(clean_scores, fpr)
    return float(np.mean(member_scores <= thr))


def _draw(member, nonmember, k, m, rng):
    mi = rng.choice(len(member), k, replace=False) if k else np.empty(0, int)
    ni = rng.choice(len(nonmember), m - k, replace=False)
    return np.concatenate([member[mi], nonmember[ni]])


def run_sweep(pools, n_items=1000, reps=12, fpr=0.05, rates=RATES, n_boot=300,
              seed=0, with_alternatives=True):
    rng = np.random.default_rng(seed + 7)
    member, nonmember, clean = pools["member"], pools["nonmember"], pools["clean"]
    tpr = _true_tpr(member, clean, fpr)
    rows = []
    for rate in rates:
        k = int(round(rate * n_items))
        for r in range(reps):
            items = _draw(member, nonmember, k, n_items, rng)
            res = estimate(items, clean, n_boot=n_boot, seed=seed * 1000 + r)
            row = {
                "true_rate": rate,
                "threshold_count": threshold_count(items, clean, fpr),
                "rogan_gladen": rogan_gladen(items, clean, fpr, tpr=1.0),
                "oracle_count": rogan_gladen(items, clean, fpr, tpr=tpr),
                "leakrate": res["rate"],
                "ci_lo": res["ci"][0],
                "ci_hi": res["ci"][1],
            }
            if with_alternatives:
                u = calibrate(items, clean)
                row["shift_mixture"] = shift_mixture(items, clean)[0]
                row["cubic"] = cubic_extrapolation(u)
                row["boot_lambda"] = bootstrap_lambda(u, seed=r)[0]
            rows.append(row)
    return rows, tpr


def summarise(rows, methods=METHODS):
    out = {}
    for rate in sorted({r["true_rate"] for r in rows}):
        sub = [r for r in rows if r["true_rate"] == rate]
        entry = {"true_rate": rate, "reps": len(sub)}
        for m in methods:
            if m not in sub[0]:
                continue
            v = np.array([r[m] for r in sub])
            entry[m] = {"mean": float(v.mean()),
                        "mae": float(np.abs(v - rate).mean())}
        lo = np.array([r["ci_lo"] for r in sub])
        hi = np.array([r["ci_hi"] for r in sub])
        entry["leakrate"]["coverage"] = float(np.mean((lo <= rate) & (rate <= hi)))
        entry["leakrate"]["ci_width"] = float(np.mean(hi - lo))
        entry["leakrate"]["ci_lo"] = float(lo.mean())
        entry["leakrate"]["ci_hi"] = float(hi.mean())
        out[("%.1f" % rate)] = entry
    return out


def mae_table(summary, methods=METHODS):
    return {m: float(np.mean([summary[k][m]["mae"] for k in summary
                              if m in summary[k]]))
            for m in methods if any(m in summary[k] for k in summary)}


def lambda_study(pools, lams=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                 n_items=1000, reps=12, rates=RATES, seed=0):
    """How much the one free knob matters, per detector strength."""
    rng = np.random.default_rng(seed + 31)
    member, nonmember, clean = pools["member"], pools["nonmember"], pools["clean"]
    err = {("%.2f" % l): [] for l in lams}
    for rate in rates:
        k = int(round(rate * n_items))
        for _ in range(reps):
            items = _draw(member, nonmember, k, n_items, rng)
            u = calibrate(items, clean)
            for l in lams:
                err["%.2f" % l].append(abs(float(leak_rate(u, l)) - rate))
    return {k: float(np.mean(v)) for k, v in err.items()}


def run_all(orders=(4, 5, 6), splits=(0, 1, 2, 3), detector="min_10",
            n_items=1000, reps=12, pool=1200, out_path=None):
    report = {"detector": detector, "n_items": n_items, "reps_per_split": reps,
              "splits": len(splits), "pool": pool, "orders": {}}
    for order in orders:
        rows, aucs, tprs, lam_err = [], [], [], []
        for s in splits:
            pools = build_score_pools(order=order, detector=detector, pool=pool,
                                      seed=s, verbose=False)
            aucs.append(auc(pools["member"], pools["nonmember"]))
            r, tpr = run_sweep(pools, n_items=n_items, reps=reps, seed=s)
            rows.extend(r)
            tprs.append(tpr)
            lam_err.append(lambda_study(pools, n_items=n_items, reps=reps, seed=s))
            print("  order %d split %d: AUC %.3f" % (order, s, aucs[-1]), flush=True)
        summary = summarise(rows)
        lam = {k: float(np.mean([d[k] for d in lam_err])) for k in lam_err[0]}
        report["orders"][str(order)] = {
            "auc": float(np.mean(aucs)),
            "tpr_at_5pct_fpr": float(np.mean(tprs)),
            "by_rate": summary,
            "mae": mae_table(summary),
            "lambda_mae": lam,
        }
        m = report["orders"][str(order)]["mae"]
        print("order %d done: AUC %.3f | leakrate MAE %.4f | count MAE %.4f"
              % (order, np.mean(aucs), m["leakrate"], m["threshold_count"]),
              flush=True)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "docs", "metrics.json")
    run_all(out_path=out)
    print("wrote %s" % out)
