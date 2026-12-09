"""
Plot query2doc's change in nDCG over BM25 by difficulty label (Part 3).

Reads the per-query CSV from analyze_query2doc_echo.py and draws grouped bars:
one group per label (Easy, Medium, Hard), one bar per collection, each the
mean change, labeled with how many queries rose and fell. Sized for one ACM
column and saved as a vector PDF for the paper and a PNG for slides.

Usage, from the repository root:
    python scripts/plot_query2doc_labels.py
    python scripts/plot_query2doc_labels.py --output paper/part3/figures/labels.pdf
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed on the server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Easy", "Medium", "Hard")

# Same blue and orange as the Part 1 figures; checked as a colorblind-safe pair.
SERIES = (("paper", "Papers", "#256abf"), ("paragraph", "Paragraphs", "#eb6834"))
INK = "#1f1f1f"     # count labels
MUTED = "#6b6b6b"   # axis labels, ticks, zero line
GRID = "#e6e6e6"    # recessive horizontal grid


def parse_args():
    parser = argparse.ArgumentParser(description="Plot query2doc's nDCG change by difficulty label.")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "results" / "query2doc_echo_study.csv",
                        help="Per-query CSV from analyze_query2doc_echo.py (default: results/query2doc_echo_study.csv)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "paper" / "part3" / "figures" / "query2doc_labels.pdf",
                        help="Output PDF; a PNG is saved next to it (default: paper/part3/figures/query2doc_labels.pdf)")
    return parser.parse_args()


def group_stats(path):
    """Return (collection, label) -> (mean change, queries that rose, queries that fell)."""
    changes = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            changes.setdefault((row["collection"], row["label"]), []).append(float(row["change"]))
    return {
        key: (float(np.mean(values)), sum(value > 0 for value in values), sum(value < 0 for value in values))
        for key, values in changes.items()
    }


def main():
    args = parse_args()
    stats = group_stats(args.csv)

    fig, ax = plt.subplots(figsize=(3.4, 2.3))  # about one ACM column wide
    x = np.arange(len(LABELS))
    width = 0.36
    all_means = []

    for number, (collection, name, color) in enumerate(SERIES):
        positions = x + (number - 0.5) * width
        means = [stats[(collection, label)][0] for label in LABELS]
        all_means.extend(means)
        # Slightly narrower than the slot, so neighboring bars are separated by a gap.
        ax.bar(positions, means, width=width - 0.04, color=color, label=name, zorder=2)

        # "rose / fell" above each bar, or below it if the mean is negative.
        for position, label, mean in zip(positions, LABELS, means):
            _, rose, fell = stats[(collection, label)]
            above = mean >= 0
            ax.text(position, mean + (0.001 if above else -0.001), f"{rose}/{fell}",
                    ha="center", va="bottom" if above else "top", fontsize=5.5, color=INK)

    # Zero line on top of the bars, so a small negative bar still reads as below it.
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=3)
    ax.set_ylim(min(min(all_means), 0) - 0.006, max(all_means) + 0.008)  # room for the count labels

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("Mean change in nDCG", color=MUTED, fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.2f}" if value else "0"))
    ax.tick_params(length=0, colors=MUTED, labelsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)  # the zero line is the baseline

    # Legend above the plot, so it cannot cover a bar.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {args.output} and {args.output.with_suffix('.png').name}")


if __name__ == "__main__":
    main()