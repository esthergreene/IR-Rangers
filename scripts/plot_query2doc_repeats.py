"""
Plot query2doc's change over BM25 against the number of query repeats n (Part 3).

Reads the CSV from query2doc_repeats_sweep.py and draws one line per
collection: the metric for each n minus plain BM25's, so 0 is BM25. The n
used for all reported runs is marked. Sized for one ACM column and saved as a
vector PDF for the paper and a PNG for slides.

Usage, from the repository root:
    python scripts/plot_query2doc_repeats.py
    python scripts/plot_query2doc_repeats.py --metric recall@100
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed on the server
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Same blue and orange as the other figures; different markers so lines do not rely on color alone.
SERIES = (("paper", "Papers", "#256abf", "o"), ("paragraph", "Paragraphs", "#eb6834", "s"))
MUTED = "#6b6b6b"   # axis labels, ticks, reference lines
GRID = "#e6e6e6"    # recessive horizontal grid
DISPLAY_NAMES = {"ndcg": "nDCG", "ndcg@5": "nDCG@5", "mrr": "MRR", "recall@100": "Recall@100"}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot query2doc's change over BM25 by number of query repeats.")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "results" / "query2doc_repeats_study.csv",
                        help="CSV from query2doc_repeats_sweep.py (default: results/query2doc_repeats_study.csv)")
    parser.add_argument("--metric", default="ndcg", choices=sorted(DISPLAY_NAMES), help="Metric to plot (default: ndcg)")
    parser.add_argument("--used", type=int, default=5, help="The n used for the reported runs, marked on the plot (default: 5)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output PDF; a PNG is saved next to it (default: paper/part3/figures/query2doc_repeats_<metric>.pdf)")
    return parser.parse_args()


def read_changes(path, metric):
    """Return collection -> sorted [(n, metric minus plain BM25's)]; the passage-only row is skipped."""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    changes = {}
    for collection in {row["collection"] for row in rows}:
        mine = [row for row in rows if row["collection"] == collection]
        baseline = next(float(row[metric]) for row in mine if row["setting"] == "bm25")
        changes[collection] = sorted(
            (int(row["setting"]), float(row[metric]) - baseline) for row in mine if row["setting"].isdigit()
        )
    return changes


def main():
    args = parse_args()
    name = DISPLAY_NAMES[args.metric]
    output = args.output or REPO_ROOT / "paper" / "part3" / "figures" / f"query2doc_repeats_{args.metric.replace('@', '')}.pdf"
    changes = read_changes(args.csv, args.metric)

    fig, ax = plt.subplots(figsize=(3.4, 2.3))  # about one ACM column wide
    for collection, label, color, marker in SERIES:
        ns, deltas = zip(*changes[collection])
        ax.plot(ns, deltas, color=color, marker=marker, markersize=4, linewidth=1.5, label=label, zorder=3)

    # Y range always includes 0 (BM25), with a margin below for the reference labels.
    all_deltas = [delta for points in changes.values() for _, delta in points]
    low, high = min(min(all_deltas), 0), max(max(all_deltas), 0)
    span = high - low
    ax.set_ylim(low - 0.15 * span, high + 0.1 * span)
    # Enough decimals that neighboring tick labels never round to the same text.
    decimals = 2 if span >= 0.04 else 3
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.{decimals}f}" if abs(value) > 1e-12 else "0"))

    # Reference lines: 0 is plain BM25; the dashed line marks the n we used.
    # Both labels sit below the lines' range, where no data point can be.
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=2)
    ax.axvline(args.used, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    ax.text(args.used * 1.06, ax.get_ylim()[0], f"n = {args.used} (used)", color=MUTED, fontsize=6, va="bottom")
    ax.text(ns[-1], 0, "BM25", color=MUTED, fontsize=6, ha="right", va="top")

    # Log scale so 1, 2, 3, 5, ... 50 are evenly spread, with the values themselves as tick labels.
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Query repeats $n$", color=MUTED, fontsize=8)
    ax.set_ylabel(f"Change in {name} vs. BM25", color=MUTED, fontsize=8)
    ax.tick_params(length=0, colors=MUTED, labelsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {output} and {output.with_suffix('.png').name}")

if __name__ == "__main__":
    main()