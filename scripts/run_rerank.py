import argparse
import json
import math
import time
import yaml
from pathlib import Path
from src.common.queries import load_queries
from src.common.trec import run_filename, write_run
from src.llm.rerank import LLMReranker

def load_baseline(path):
    """Goal here is to get the orig BM25 reults from the run file."""
    results = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            query_id, _, doc_id, rank, score, _ = line.split()

            if query_id not in results:
                results[query_id] = []

            results[query_id].append((doc_id, int(rank), float(score)))

    for query_id in results:
        results[query_id].sort(key=lambda x: x[1])

    return results

def load_candidate_text(collection, doc_ids, processed_dir):
    """Reranking documents"""
    documents = {}
    remaining = set(doc_ids)

    if collection == "paper":
        path = processed_dir / "paper_metadata.jsonl"
    else:
        path = processed_dir / "paragraphs.jsonl"

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            doc_id = record["doc_id"]

            if doc_id not in remaining:
                continue

            if collection == "paper":
                title = record.get("title") or ""
                abstract = record.get("abstract") or ""
                documents[doc_id] = f"{title}\n\n{abstract}"
            else:
                documents[doc_id] = record["text"]

            remaining.remove(doc_id)

            if not remaining:
                break

        if remaining:
            raise ValueError(f"Could not find text for {len(remaining)} documents.")

        return documents

def rerank_query(query, baseline, documents, reranker, rerank_depth, output_depth):
    candidates = baseline[:rerank_depth]
    remaining = baseline[rerank_depth:output_depth]

    passages = [
        documents[doc_id]
        for doc_id, _, _ in candidates
    ]

    scores = reranker.score(query, passages)

    if len(scores) != len(candidates):
        raise ValueError("Number of scores does not match number of candidates.")

    if not all(math.isfinite(score) for score in scores):
        raise ValueError("The LLM returned an invalid score.")

    ranked = [
        (candidate[0], score)
        for candidate, score in zip(candidates, scores)
    ]

    ranked.sort(key=lambda x: x[1], reverse=True)

    ordered_ids = [doc_id for doc_id, _ in ranked]

    ordered_ids.extend(doc_id for doc_id, _, _ in remaining)

    return [
        (doc_id, float(output_depth - i))
        for i, doc_id in enumerate(ordered_ids)
    ]

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--collection", choices=["paper", "paragraph"], required=True)
    parser.add_argument("--queries", choices=["study", "test"], required=True)
    parser.add_argument("--config", default="config/rerank.yaml")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--run-name", default="rerank")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()


    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    rerank_depth = config["retrieval"]["rerank_depth"]
    output_depth = config["retrieval"]["output_depth"]
    output_dir = Path(config["output_dir"])

    if not 0 < rerank_depth <= output_depth:
        raise ValueError("Invalid reranking depth.")

    query_path = Path("data/raw") / f"{args.queries.capitalize()}.json" 
    queries = load_queries(query_path)

    if args.limit_queries is not None:
        if args.limit_queries <= 0:
            raise ValueError("Query limit must be positive.")

        queries = queries[:args.limit_queries]

    # lets us choose a different baseline without replacing our original results
    baseline_name = args.baseline or config["retrieval"]["baseline"]
    baseline_path = output_dir / run_filename(args.collection, baseline_name, args.queries)
    baseline = load_baseline(baseline_path)
    candidate_ids = set()

    for query in queries:
        ranked = baseline.get(query.query_id, [])

        if len(ranked) < output_depth:
            raise ValueError(f"Not enough baseline results for query {query.query_id}.")

        candidate_ids.update(doc_id for doc_id, _, _ in ranked[:rerank_depth])

    print(f"Loaded {len(queries)} queries.")
    print(f"Loading text for {len(candidate_ids)} documents...")

    documents = load_candidate_text(args.collection, candidate_ids, Path(args.processed))

    # figures out where we're saving our results
    run_name = args.run_name

    if args.limit_queries is not None:
        run_name = f"{run_name}_sample{args.limit_queries}"

    output_path = output_dir / run_filename(args.collection, run_name, args.queries)

    results = {}

    # makes sure don't accidentally overwrite an existing run
    if output_path == baseline_path:
        raise ValueError("Output file cannot be the baseline file.")

    if output_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"{output_path} already exists. Use --resume to continue."
            )

        # completed queries
        saved_results = load_baseline(output_path)

        for query in queries:
            ranked = saved_results.get(query.query_id, [])

            if len(ranked) == output_depth:
                results[query.query_id] = [
                    (doc_id, score)
                    for doc_id, _, score in ranked
                ]

        print(f"Resuming with {len(results)} completed queries.")

    if len(results) == len(queries):
        print("All queries are already completed.")
        return

    print("Loading LLM...")

    reranker = LLMReranker(config)
    start = time.perf_counter()

    for i, query in enumerate(queries, start=1):

        # skip queries
        if query.query_id in results:
            continue

        results[query.query_id] = rerank_query(query.text, baseline[query.query_id], documents, reranker, rerank_depth, output_depth)

        elapsed = time.perf_counter() - start

        print(
            f"Query {i}/{len(queries)} completed "
            f"({elapsed:.1f} seconds elapsed)",
            flush=True
        )

        # save to temporary file
        temp_path = output_path.with_suffix(".tmp")
        num_lines = write_run(temp_path, results, run_id=run_name)
        temp_path.replace(output_path)

        print(f"Saved {num_lines} results to {output_path}")
        print(f"Total reranking time: {time.perf_counter() - start:.1f} seconds")

if __name__ == "__main__":
    main()
