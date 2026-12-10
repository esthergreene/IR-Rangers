"""
HyDE dense retrieval (Part 3): search with the embedding of an LLM-written
answer passage, averaged with the query's own embedding.

HyDE (Gao et al., 2023, "Precise Zero-Shot Dense Retrieval without Relevance
Labels") asks an LLM to write a hypothetical document that answers the query.
The passage may get facts wrong, but it uses the vocabulary and style of a real
answer, so its embedding lands closer to relevant documents than the short
query's does. The search vector is the mean of the query embedding and the
passage embedding(s), as in the paper.

We reuse the passages generated for query2doc (Qwen2.5-3B, greedy, pinned
revision) in generated_queries/query2doc_<set>.jsonl, so the same LLM text is
used two ways: as BM25 expansion (query2doc) and as a dense embedding (HyDE).

Steps for each query:
    1. Clean the query and passage the same way as the indexed paragraphs.
    2. Encode both with the fine-tuned dense encoder (normalized vectors).
    3. Average the vectors and renormalize: the index stores unit vectors and
       is searched by inner product, so a unit vector makes scores cosines.
    4. Search the paragraph index. For papers, take the top --paragraph-depth
       paragraphs and rank each paper by its best one (MaxP), as in Part 2.

Usage, from the repository root (always pass the index and checkpoint
together: the fine-tuned index only works with the encoder that built it):
    python scripts/run_hyde.py --collection paper --queries study \
        --index data/processed_neural/dense_run1/paragraph_dense.faiss \
        --checkpoint checkpoints/dense/run1/best_model
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.maxp import load_paper_of, maxp  # noqa: E402
from src.common.queries import load_queries  # noqa: E402
from src.common.trec import run_filename, write_run  # noqa: E402
from src.model.dense import DenseSearcher  # noqa: E402
from src.preprocessing.tokenizer import clean_for_encoder, load_cleaning_config  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
# The cleaning settings build_text_collections.py used for the paragraphs. It
# saves a copy next to paragraphs.jsonl; this is the original it copies.
DEFAULT_CLEANING_CONFIG = REPO_ROOT / "config" / "preprocessing_neural.yaml"
QUERY_FILES = {"train": "Train.json", "study": "Study.json", "test": "Test.json"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run HyDE dense retrieval and write a TREC run file.")
    parser.add_argument("--collection", choices=["paper", "paragraph"], required=True)
    parser.add_argument("--queries", choices=sorted(QUERY_FILES), required=True)
    # Required on purpose: without --checkpoint the zero-shot encoder would
    # search an index built by the fine-tuned one, with no error message.
    parser.add_argument("--index", type=Path, required=True, help="Dense paragraph index (.faiss)")
    parser.add_argument("--checkpoint", required=True, help="Encoder that built --index")
    parser.add_argument("--passages", type=Path, default=None,
                        help="Generated passages (default: generated_queries/query2doc_<queries>.jsonl)")
    parser.add_argument("--run-name", default="hyde", help="Model name in the run file name (default: hyde)")
    parser.add_argument("--neural-processed", type=Path, default=REPO_ROOT / "data" / "processed_neural")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--paragraph-depth", type=int, default=2000,
                        help="Paragraphs retrieved before MaxP, paper collection only (default: 2000, as in Part 2)")
    parser.add_argument("--limit-queries", type=int, default=None, help="Only run the first N queries (for quick tests)")
    return parser.parse_args()


def load_passages(path):
    """
    Read generated passages: query_id -> list of passage texts.

    Each line has "query_id" and either "passage" (one greedy passage, as the
    query2doc files have) or "passages" (a list, e.g. 8 sampled passages).
    Empty passages are dropped.
    """
    passages = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            texts = record.get("passages") or [record.get("passage", "")]
            passages[str(record["query_id"])] = [t for t in texts if t.strip()]
    return passages


def hyde_vector(encoder, query_text, passage_texts):
    """
    Return the HyDE search vector: the mean of the query embedding and each
    passage embedding, renormalized to length 1.

    If a query has no passage, this is just the query embedding, so that query
    is searched exactly like the plain Dense model.
    """
    vectors = encoder.encode_documents([query_text] + passage_texts)  # one normalized row per text
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def check_inputs(args):
    """
    Stop early, with one clear message, if a file the run needs is missing,
    instead of failing after the encoder and index have loaded.
    """
    needed = [args.index, args.index.with_name(args.index.stem + "_ids.json")]
    if args.collection == "paper":
        needed.append(args.neural_processed / "paragraphs.jsonl")  # paragraph -> paper map for MaxP
    if not args.checkpoint.startswith("sentence-transformers/"):
        needed.append(Path(args.checkpoint))  # a local fine-tuned checkpoint folder
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(missing))


def main():
    args = parse_args()
    run_name = args.run_name
    check_inputs(args)

    queries = load_queries(RAW_DIR / QUERY_FILES[args.queries])
    if args.limit_queries:
        queries = queries[: args.limit_queries]

    passages_path = args.passages or REPO_ROOT / "generated_queries" / f"query2doc_{args.queries}.jsonl"
    passages = load_passages(passages_path)
    missing = [q.query_id for q in queries if q.query_id not in passages]
    if missing:
        sys.exit(f"{len(missing)} queries have no passage in {passages_path} (first: {missing[:5]})")
    no_passage = sum(1 for q in queries if not passages[q.query_id])
    print(f"Passages from {passages_path} ({no_passage} queries with an empty passage use the query alone)")

    # Queries and passages get the same cleaning as the indexed paragraphs.
    # Use the copy saved with the paragraphs if it is there; otherwise the
    # original config, which has the same settings unless someone changed it.
    config_path = args.neural_processed / "preprocessing_config.yaml"
    if not config_path.exists():
        config_path = DEFAULT_CLEANING_CONFIG
    print(f"Cleaning settings from {config_path}")
    cleaning = load_cleaning_config(config_path)

    print(f"Loading encoder {args.checkpoint} and index {args.index}...")
    searcher = DenseSearcher(index_path=args.index, model_name=args.checkpoint)
    encoder = searcher.model  # the DenseModel: encode_documents() and search_vector()

    paper_of = None
    if args.collection == "paper":
        paper_of = load_paper_of(args.neural_processed / "paragraphs.jsonl")
        print(f"  papers ranked by their best paragraph (MaxP) in the top {args.paragraph_depth:,}")

    results = {}
    start = time.perf_counter()
    for query in queries:
        query_text = clean_for_encoder(query.text, **cleaning)
        passage_texts = [clean_for_encoder(p, **cleaning) for p in passages[query.query_id]]
        passage_texts = [p for p in passage_texts if p.strip()]  # cleaning can empty a passage
        vector = hyde_vector(encoder, query_text, passage_texts)

        if args.collection == "paragraph":
            results[query.query_id] = encoder.search_vector(vector, k=args.k)
        else:
            paragraphs = encoder.search_vector(vector, k=args.paragraph_depth)
            results[query.query_id] = maxp(paragraphs, paper_of, k=args.k)
    seconds = time.perf_counter() - start

    path = args.output / run_filename(args.collection, run_name, args.queries)
    num_lines = write_run(path, results, run_id=run_name)
    print(f"Wrote {num_lines:,} lines for {len(queries):,} queries to {path}")
    print(f"Average time: {1000 * seconds / len(queries):.1f} ms per query (encoding and search)")

    short = sum(1 for ranked in results.values() if len(ranked) < args.k)
    if short:
        print(f"{short} queries returned fewer than {args.k} results (raise --paragraph-depth)")


if __name__ == "__main__":
    main()
