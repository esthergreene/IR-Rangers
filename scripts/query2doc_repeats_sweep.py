"""
Sensitivity of query2doc to the number of query repeats n (Part 3).

Searches BM25 with q+ = concat(q x n, passage) for several values of n, plus
the original query alone (plain BM25) and the passage alone, and evaluates
each on the Study queries. This analyzes the n = 5 setting chosen in advance;
it is not tuning, since Study results are what we report.

Reuses the saved passages, so no generation is needed. Each collection's
index is loaded once and searched for every setting.

Writes results/query2doc_repeats_<queries>.csv, one row per (collection, setting).

Usage, from the repository root:
    python scripts/query2doc_repeats_sweep.py
    python scripts/query2doc_repeats_sweep.py --repeats 1 3 5 10
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from ranx import Qrels, Run, evaluate

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.bm25_config import load_bm25_params  # noqa: E402
from src.common.queries import load_queries  # noqa: E402
from src.index.indexer import load_index  # noqa: E402
from src.model.bm25 import BM25Model  # noqa: E402
from src.preprocessing.tokenizer import Tokenizer  # noqa: E402
from src.query2doc.expand import expand_query, load_passages  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
QUERY_FILES = {"train": "Train.json", "study": "Study.json"}
COLLECTION_FILES = {"paper": "paper_index.json", "paragraph": "paragraph_index.json"}
METRICS = ["ndcg", "ndcg@5", "mrr", "recall@100"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate query2doc for several numbers of query repeats.")
    parser.add_argument("--queries", choices=sorted(QUERY_FILES), default="study",
                        help="Query set (default: study; needs saved passages and QRELs)")
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2, 3, 5, 10, 20, 50],
                        help="Values of n to evaluate (default: 1 2 3 5 10 20 50)")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV output (default: results/query2doc_repeats_<queries>.csv)")
    return parser.parse_args()


def query_texts(queries, passages, setting):
    """
    Return query_id -> the text BM25 searches for one setting.

    setting is "bm25" (original query), "passage" (passage alone), or an int n
    (the query repeated n times, then the passage).
    """
    texts = {}
    for query in queries:
        passage = passages[query.query_id]["passage"]
        if setting == "bm25":
            texts[query.query_id] = query.text
        elif setting == "passage":
            texts[query.query_id] = passage
        else:
            texts[query.query_id] = expand_query(query.text, passage, setting)
    return texts


def score_setting(model, tokenizer, texts, qrels):
    """Search every query, keep the top 100, and return ranx's mean scores."""
    run_dict = {}
    for query_id, text in texts.items():
        ranked = model.search(tokenizer.tokenize(text), k=100)
        if ranked:
            run_dict[query_id] = {doc_id: float(score) for doc_id, score in ranked}
    # Aligned to the QRELs as in src/eval/evaluation.py, so means match the tables.
    run = Run(run_dict).make_comparable(qrels)
    return evaluate(qrels, run, METRICS)


def main():
    args = parse_args()
    output = args.output or RESULTS_DIR / f"query2doc_repeats_{args.queries}.csv"
    passages_path = REPO_ROOT / "generated_queries" / f"query2doc_{args.queries}.jsonl"
    if not passages_path.exists():
        sys.exit(f"{passages_path.relative_to(REPO_ROOT)} not found; generate passages for {args.queries} first.")

    queries = load_queries(RAW_DIR / QUERY_FILES[args.queries])
    passages = load_passages(passages_path)
    tokenizer = Tokenizer(config_path=PROCESSED_DIR / "preprocessing_config.yaml")
    settings = ["bm25", "passage", *sorted(set(args.repeats))]

    rows = []
    for collection, index_file in COLLECTION_FILES.items():
        print(f"\nLoading {collection} index...")
        index = load_index(PROCESSED_DIR / index_file)
        k1, b = load_bm25_params(collection)
        model = BM25Model(index, k1=k1, b=b)
        qrels = Qrels.from_file(str(RAW_DIR / f"{args.queries.capitalize()}_{collection}_qrel.tsv"), kind="trec")

        for setting in settings:
            start = time.perf_counter()
            scores = score_setting(model, tokenizer, query_texts(queries, passages, setting), qrels)
            rows.append({"collection": collection, "setting": setting,
                         **{metric: round(scores[metric], 4) for metric in METRICS}})
            print(f"  {str(setting):>8}  " + "  ".join(f"{metric} {scores[metric]:.3f}" for metric in METRICS)
                  + f"  ({time.perf_counter() - start:.0f}s)")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {output.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()