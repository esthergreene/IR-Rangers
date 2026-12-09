"""
Write query2doc expanded queries as query files.

Each query becomes the original query repeated query_repeats times followed by 
its generated passage (src/query2doc/expand.py). The output has the same format 
as Study.json and Test.json, so scripts/run_retrieval.py can search with it 
through --query-file and otherwise runs unchanged.

Reads generated_queries/query2doc_<set>.jsonl and writes 
generated_queries/query2doc_expanded_<set>_r<repeats>.json. 
Each entry keeps the original query next to the expanded one.

With --passage-only, the query is just the generated passage, with no copies of
the original query. That is the simple form of HyDE for dense retrieval: the
encoder embeds the hypothetical answer instead of the question. Writes
generated_queries/hyde_passage_<set>.json.
"""
import argparse 
import json 
import sys 
from pathlib import Path 
import yaml 

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.queries import load_queries # noqa: E402
from src.query2doc.expand import expand_query, load_passages # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "query2doc.yaml"
QUERY_FILES = {"train": "Train.json", "study": "Study.json", "test": "Test.json"}

def parse_args(): 
    parser = argparse.ArgumentParser(description="Write query2doc expanded query files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="query2doc config (default: config/query2doc.yaml)")
    parser.add_argument("--queries", nargs="+", choices=sorted(QUERY_FILES), default=["study", "test"], help="Query sets to expadn (default: study test)")
    parser.add_argument("--repeats", type=int, default=None, help="Times to repeat the query (default: expansion.query_repeats from the config)")
    parser.add_argument("--passage-only", action="store_true", help="Use only the passage as the query (HyDE, passage-only); ignores --repeats")
    return parser.parse_args()

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    repeats = args.repeats if args.repeats is not None else config["expansion"]["query_repeats"]
    output_dir = REPO_ROOT / config["output_dir"]

    for query_set in args.queries:
        passages_path = output_dir / f"query2doc_{query_set}.jsonl"
        if not passages_path.exists():
            sys.exit(f"{passages_path.relative_to(REPO_ROOT)} not found; "
                     f"run scripts/generate_query2doc.py --queries {query_set} first.")
        passages = load_passages(passages_path)
        queries = load_queries(RAW_DIR / QUERY_FILES[query_set])

        # A query without a passage would silently fall back to plain BM25 and skew the comparison
        missing = [query.query_id for query in queries if query.query_id not in passages]
        if missing:
            sys.exit(f"{len(missing)} {query_set} queries have no passage (first: {missing[:5]}); "
                     "finish generation first.")

        expanded = []
        empty = 0
        for query in queries:
            passage = passages[query.query_id]["passage"]
            empty += not passage.strip()
            if args.passage_only:
                # An empty passage would make an empty query, so fall back to
                # the original query (the count of these is printed below).
                text = passage.strip() or query.text
            else:
                text = expand_query(query.text, passage, repeats)
            expanded.append({
                "query_id": query.query_id, 
                "query": text, 
                "label": query.label, 
                "original_query": query.text,
            })

        if args.passage_only:
            output = output_dir / f"hyde_passage_{query_set}.json"
        else:
            output = output_dir / f"query2doc_expanded_{query_set}_r{repeats}.json"
        with open(output, "w", encoding="utf-8") as f:
            json.dump(expanded, f, indent=2, ensure_ascii=False)
            f.write("\n")
        note = f"  ({empty} with an empty passage)" if empty else ""
        print(f"{query_set}: wrote {len(expanded):,} expanded queries to {output.relative_to(REPO_ROOT)}{note}")


if __name__ == "__main__":
    main()