"""Render the two experiment figures from a saved metrics.json file."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


PAPER = "#fbfaf6"
INK = "#162c35"
MUTED = "#4f6369"
TEAL = "#176675"
RUST = "#a05036"
GRID = "#dedfd9"


def accuracy_plot(results, path):
    runs = results["runs"]
    scores = 100 * np.array([
        [run[name]["accuracy"] for name in ("cifar10", "cifar10_1_v6")]
        for run in runs
    ])
    average = scores.mean(axis=0)
    gap = average[1] - average[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.3), facecolor=PAPER)
    fig.subplots_adjust(left=.13, right=.94, bottom=.24, top=.76)
    ax.set_facecolor(PAPER)
    fig.text(.07, .90, "Same model, two test sets", color=INK, fontsize=22, weight="bold")
    fig.text(.07, .83, "One line per checkpoint. The dark line shows the mean across seeds.", color=MUTED, fontsize=10)
    fig.text(.07, .055, f"Mean accuracy change  {gap:+.2f} percentage points", color=INK, fontsize=11, weight="bold")
    ax.plot([0, 1], scores.T, color="#75979d", lw=1.2, marker="o", ms=4, alpha=.75)
    ax.plot([0, 1], average, color=TEAL, lw=3, marker="o", ms=7)
    ax.annotate(f"{average[0]:.2f}%", (0, average[0]), xytext=(-10, 0), textcoords="offset points",
                color=INK, weight="bold", va="center", ha="right")
    ax.annotate(f"{average[1]:.2f}%", (1, average[1]), xytext=(10, 0), textcoords="offset points",
                color=INK, weight="bold", va="center", ha="left")
    ax.set_xlim(-.3, 1.3)
    ax.set_ylim(scores.min() - 3, scores.max() + 3)
    ax.set_xticks([0, 1], ["CIFAR-10\n10,000 images", "CIFAR-10.1 v6\n2,000 images"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, pad=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def class_gap_plot(results, path):
    runs = results["runs"]
    original = np.array([run["cifar10"]["per_class_accuracy"] for run in runs])
    fresh = np.array([run["cifar10_1_v6"]["per_class_accuracy"] for run in runs])
    gaps = 100 * (fresh - original).mean(axis=0)
    order = gaps.argsort()
    labels = np.array(results["class_order"])[order]
    gaps = gaps[order]

    fig, ax = plt.subplots(figsize=(7.2, 5.1), facecolor=PAPER)
    fig.subplots_adjust(left=.20, right=.93, bottom=.16, top=.78)
    ax.set_facecolor(PAPER)
    fig.text(.07, .91, "Accuracy change by class", color=INK, fontsize=22, weight="bold")
    fig.text(.07, .85, "CIFAR-10.1 v6 minus CIFAR-10, averaged across training seeds.", color=MUTED, fontsize=10)
    bars = ax.barh(labels, gaps, color=np.where(gaps >= 0, TEAL, RUST), height=.61)
    ax.bar_label(bars, labels=[f"{gap:+.1f}" for gap in gaps], padding=5, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(min(0, gaps.min()) - 3, max(0, gaps.max()) + 3)
    ax.axvline(0, color=MUTED, linewidth=.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlabel("Change in accuracy (percentage points)", color=MUTED, labelpad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, pad=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    results = json.loads(args.metrics.read_text(encoding="utf-8"))
    accuracy_plot(results, args.metrics.parent / "accuracy.png")
    class_gap_plot(results, args.metrics.parent / "class-gaps.png")
