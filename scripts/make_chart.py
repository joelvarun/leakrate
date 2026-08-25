"""Render docs/before_after.png from the measured sweep in docs/metrics.json.

Left panel: what each method reports as the leak rate, against the rate that was
actually planted. Right panel: mean absolute error of the two competing methods
as the membership detector gets weaker.

    python scripts/make_chart.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(ROOT, "docs", "metrics.json")
OUT = os.path.join(ROOT, "docs", "before_after.png")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e3e2df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
HEADLINE_ORDER = "5"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=3, width=1.0)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def main():
    with open(METRICS, encoding="utf-8") as fh:
        report = json.load(fh)
    head = report["orders"][HEADLINE_ORDER]
    by_rate = head["by_rate"]
    rates = np.array(sorted(float(k) for k in by_rate))
    keys = ["%.1f" % r for r in rates]

    counted = np.array([by_rate[k]["threshold_count"]["mean"] for k in keys])
    ours = np.array([by_rate[k]["leakrate"]["mean"] for k in keys])
    lo = np.array([by_rate[k]["leakrate"]["ci_lo"] for k in keys])
    hi = np.array([by_rate[k]["leakrate"]["ci_hi"] for k in keys])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.9), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.13, wspace=0.26)

    style_axes(ax1)
    ax1.plot(rates, rates, color=INK_SOFT, linewidth=1.2, linestyle=(0, (4, 3)),
             zorder=1)
    mid = rates[len(rates) // 2]
    ax1.annotate("truth", xy=(mid, mid), xytext=(8, -14),
                 textcoords="offset points", color=INK_SOFT, fontsize=9,
                 ha="left")

    ax1.fill_between(rates, lo, hi, color=BLUE, alpha=0.16, linewidth=0, zorder=2)
    ax1.plot(rates, ours, color=BLUE, linewidth=2.0, marker="o", markersize=6,
             markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4,
             label="leakrate (mean, with 95% interval)")
    ax1.plot(rates, counted, color=ORANGE, linewidth=2.0, marker="s",
             markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=3,
             label="detect and count at 5% FPR")

    ax1.annotate("leakrate", xy=(rates[-1], ours[-1]), xytext=(-2, 12),
                 textcoords="offset points", color=BLUE, fontsize=10,
                 fontweight="bold", ha="right")
    ax1.annotate("detect and count", xy=(rates[-1], counted[-1]), xytext=(-2, -18),
                 textcoords="offset points", color=ORANGE, fontsize=10,
                 fontweight="bold", ha="right")

    ax1.set_xlabel("true leak rate of the benchmark", color=INK_SOFT, fontsize=10)
    ax1.set_ylabel("estimated leak rate", color=INK_SOFT, fontsize=10)
    ax1.set_xlim(-0.02, 0.55)
    ax1.set_ylim(-0.02, 0.58)
    ax1.set_title("Detector AUC %.2f, %d item benchmarks"
                  % (head["auc"], report["n_items"]),
                  color=INK, fontsize=10.5, loc="left", pad=8)
    leg = ax1.legend(loc="upper left", frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_SOFT)

    style_axes(ax2)
    orders = sorted(report["orders"], key=lambda o: report["orders"][o]["auc"])
    aucs = [report["orders"][o]["auc"] for o in orders]
    mae_count = [report["orders"][o]["mae"]["threshold_count"] for o in orders]
    mae_ours = [report["orders"][o]["mae"]["leakrate"] for o in orders]

    x = np.arange(len(orders))
    w = 0.34
    ax2.bar(x - w / 2 - 0.01, mae_count, w, color=ORANGE, zorder=3,
            label="detect and count")
    ax2.bar(x + w / 2 + 0.01, mae_ours, w, color=BLUE, zorder=3, label="leakrate")
    for xi, v in zip(x - w / 2 - 0.01, mae_count):
        ax2.annotate("%.3f" % v, xy=(xi, v), xytext=(0, 4), textcoords="offset points",
                     ha="center", fontsize=9, color=INK)
    for xi, v in zip(x + w / 2 + 0.01, mae_ours):
        ax2.annotate("%.3f" % v, xy=(xi, v), xytext=(0, 4), textcoords="offset points",
                     ha="center", fontsize=9, color=INK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["AUC %.2f" % a for a in aucs])
    ax2.set_xlabel("membership detector strength", color=INK_SOFT, fontsize=10)
    ax2.set_ylabel("mean absolute error of the estimated rate",
                   color=INK_SOFT, fontsize=10)
    ax2.set_ylim(0, max(mae_count) * 1.25)
    ax2.set_title("Error across detector strengths", color=INK, fontsize=10.5,
                  loc="left", pad=8)
    leg2 = ax2.legend(loc="upper right", frameon=False, fontsize=9)
    for t in leg2.get_texts():
        t.set_color(INK_SOFT)

    fig.suptitle("Estimating how much of a benchmark leaked into training",
                 color=INK, fontsize=14, fontweight="bold", x=0.07, y=0.95,
                 ha="left")
    fig.text(0.07, 0.875,
             "Ground truth membership is known exactly: %d splits of the Python "
             "standard library, %d benchmarks per rate."
             % (report["splits"], report["reps_per_split"] * report["splits"]),
             color=INK_SOFT, fontsize=10, ha="left")

    fig.savefig(OUT, dpi=170, facecolor=SURFACE)
    print("wrote %s" % OUT)
    for k in keys:
        e = by_rate[k]
        print("  true %s: count %.3f | leakrate %.3f [%.3f, %.3f] coverage %.2f"
              % (k, e["threshold_count"]["mean"], e["leakrate"]["mean"],
                 e["leakrate"]["ci_lo"], e["leakrate"]["ci_hi"],
                 e["leakrate"]["coverage"]))


if __name__ == "__main__":
    if not os.path.exists(METRICS):
        sys.exit("run the benchmark first: python -m leakrate.benchmark")
    main()
