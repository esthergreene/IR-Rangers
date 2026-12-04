"""
Per-query analysis of query2doc: does echoing the query hurt? (Part 3)

For each query, the echo rate is the share of the generated passage's tokens
that are also query terms, after the same tokenization BM25 uses. A passage
that mostly restates the query adds weight to words BM25 already had; one that
paraphrases adds new vocabulary. This script relates each query's echo rate
(and the number of new terms its passage adds) to how much query2doc changed
its score over plain BM25.

Needs the BM25 and query2doc run files in runs/ and the passages in
generated_queries/. Writes one row per (collection, query) to
results/query2doc_echo_<queries>.csv and prints a summary: Spearman
correlations, then the score change by echo-rate tercile, by label, and by
whether the passage hit max_new_tokens.

Usage, from the repository root:
    python scripts/analyze_query2doc_echo.py
    python scripts/analyze_query2doc_echo.py --metric recall@100
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from ranx import Qrels, Run, evaluate
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.trec import run_filename  # noqa: E402
from src.preprocessing.tokenizer import Tokenizer  # noqa: E402
from src.query2doc.expand import load_passages  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
COLLECTIONS = ["paper", "paragraph"]
LABELS = ("Easy", "Medium", "Hard")


def parse_args():
    parser = argparse.ArgumentParser(description="Relate query2doc's per-query gains to how much each passage echoes its query.")
    parser.add_argument("--queries", choices=["train", "study"], default="study",
                        help="Query set (default: study; Test QRELs are withheld)")
    parser.add_argument("--metric", default="ndcg", help="ranx metric to compare per query (default: ndcg)")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV output (default: results/query2doc_echo_<queries>.csv)")
    return parser.parse_args()


def echo_stats(query_tokens, passage_tokens):
    """
    Measure how much a passage repeats its query.

    Args:
        query_tokens (list of str): Tokenized query.
        passage_tokens (list of str): Tokenized passage.

    Returns:
        tuple of (float, int): The echo rate (share of passage tokens that are
        query terms, counting every occurrence; NaN for an empty passage) and
        the number of distinct passage terms not in the query.
    """
    if not passage_tokens:
        return float("nan"), 0
    query_terms = set(query_tokens)
    echoed = sum(token in query_terms for token in passage_tokens)
    return echoed / len(passage_tokens), len(set(passage_tokens) - query_terms)


def per_query_scores(qrels, run_path, metric):
    """
    Score one run per query.

    The run is first aligned to the QRELs, as in src/eval/evaluation.py, so
    queries without judgments are left out and the mean matches the tables.

    Returns:
        dict: query_id -> score.
    """
    run = Run.from_file(str(run_path), kind="trec")
    run = run.make_comparable(qrels)
    evaluate(qrels, run, metric)
    return dict(run.scores[metric])


def describe(name, changes):
    """Print one group's mean change and how many queries got better or worse."""
    if not changes:
        print(f"    {name:<26} n=  0")
        return
    changes = np.array(changes)
    print(f"    {name:<26} n={len(changes):>3}  mean change {changes.mean():+.3f}  "
          f"better {(changes > 0).sum():>3}  worse {(changes < 0).sum():>3}")


def summarize(rows):
    """Print correlations and group means for one collection's rows."""
    valid = [row for row in rows if not np.isnan(row["echo_rate"])]
    changes = [row["change"] for row in valid]
    for column in ("echo_rate", "new_terms"):
        rho, p_value = spearmanr([row[column] for row in valid], changes)
        print(f"  Spearman({column}, change) = {rho:+.3f}  (p = {p_value:.3f})")

    echo_rates = np.array([row["echo_rate"] for row in valid])
    low_cut, high_cut = np.quantile(echo_rates, [1 / 3, 2 / 3])
    groups = np.digitize(echo_rates, [low_cut, high_cut], right=True)  # 0 low, 1 middle, 2 high
    print("  By echo rate (terciles):")
    for number, name in enumerate((f"low (<= {low_cut:.2f})", "middle", f"high (> {high_cut:.2f})")):
        describe(name, [row["change"] for row, group in zip(valid, groups) if group == number])

    print("  By label:")
    for label in LABELS:
        describe(label, [row["change"] for row in rows if row["label"] == label])

    print("  By passage length:")
    describe("hit max_new_tokens", [row["change"] for row in rows if row["hit_limit"]])
    describe("finished on its own", [row["change"] for row in rows if not row["hit_limit"]])


def main():
    args = parse_args()
    output = args.output or RESULTS_DIR / f"query2doc_echo_{args.queries}.csv"
    tokenizer = Tokenizer(config_path=PROCESSED_DIR / "preprocessing_config.yaml")
    passages = load_passages(REPO_ROOT / "generated_queries" / f"query2doc_{args.queries}.jsonl")

    # Echo statistics depend only on the query and passage, not the collection.
    stats = {}
    for query_id, record in passages.items():
        echo_rate, new_terms = echo_stats(tokenizer.tokenize(record["query"]), tokenizer.tokenize(record["passage"]))
        stats[query_id] = {
            "label": record["label"],
            "hit_limit": record["hit_limit"],
            "num_tokens": record["num_tokens"],
            "echo_rate": echo_rate,
            "new_terms": new_terms,
        }

    rows = []
    for collection in COLLECTIONS:
        qrels = Qrels.from_file(str(RAW_DIR / f"{args.queries.capitalize()}_{collection}_qrel.tsv"), kind="trec")
        bm25 = per_query_scores(qrels, RUNS_DIR / run_filename(collection, "bm25", args.queries), args.metric)
        query2doc = per_query_scores(qrels, RUNS_DIR / run_filename(collection, "query2doc", args.queries), args.metric)

        print(f"\n--- {collection.upper()} ({args.queries}, {args.metric}) ---")
        print(f"  mean BM25 {np.mean(list(bm25.values())):.3f}, query2doc {np.mean(list(query2doc.values())):.3f}"
              "  (should match the evaluation table)")

        collection_rows = [
            {"collection": collection, "query_id": query_id, **stats[query_id],
             "bm25": bm25[query_id], "query2doc": query2doc[query_id],
             "change": query2doc[query_id] - bm25[query_id]}
            for query_id in bm25
        ]
        summarize(collection_rows)
        rows.extend(collection_rows)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows):,} rows to {output.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()