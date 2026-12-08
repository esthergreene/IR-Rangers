"""
Choose the few-shot examples for query2doc prompts (Part 3).

Pairs each Train query with one of its relevant paragraphs, filters the pairs
with the fewshot settings in config/query2doc.yaml, and draws per_label
examples from each difficulty label with a fixed seed. Only Train queries are
used: Study and Test are reserved for evaluation.

The math filter reads the raw paper JSON files, since the cleaned collection
has its math removed. Example text is cleaned with the config saved next to
the cleaned collection, so it matches the collection exactly.

Writes generated_queries/fewshot_examples.json (part of the submission):
settings, input paths, pool sizes, and the chosen examples. An existing file
is kept unless --force is given, since generated passages depend on it.

Usage, from the repository root:
    python scripts/select_fewshot.py
    python scripts/select_fewshot.py --force
"""
import argparse
import json
import sys
import textwrap
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.qrels import read_qrels  # noqa: E402
from src.common.queries import load_queries  # noqa: E402
from src.preprocessing.tokenizer import load_cleaning_config  # noqa: E402
from src.query2doc.fewshot import LABELS, build_pool, draw_examples, load_raw_paragraphs  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
NEURAL_DIR = REPO_ROOT / "data" / "processed_neural"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "query2doc.yaml"
OUTPUT_NAME = "fewshot_examples.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Choose few-shot examples for query2doc prompts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="query2doc config (default: config/query2doc.yaml)")
    parser.add_argument("--queries", type=Path, default=RAW_DIR / "Train.json",
                        help="Train query file (default: data/raw/Train.json)")
    parser.add_argument("--qrels", type=Path, default=RAW_DIR / "Train_paragraph_qrel.tsv",
                        help="Train paragraph QRELs (default: data/raw/Train_paragraph_qrel.tsv)")
    parser.add_argument("--data", type=Path, default=RAW_DIR / "JSON Files",
                        help="Folder of raw paper JSON files (default: data/raw/JSON Files)")
    parser.add_argument("--cleaning", type=Path, default=NEURAL_DIR / "preprocessing_config.yaml",
                        help="Cleaning config saved with the cleaned collection "
                             "(default: data/processed_neural/preprocessing_config.yaml)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output file (default: <output_dir from config>/fewshot_examples.json)")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    return parser.parse_args()


def relative(path):
    """Path relative to the repo root when possible, so the saved file has no machine-specific paths."""
    try:
        return str(Path(path).absolute().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    settings = config["fewshot"]
    output = args.output or REPO_ROOT / config["output_dir"] / OUTPUT_NAME

    if output.exists() and not args.force:
        sys.exit(f"{relative(output)} already exists; generated passages may depend on it. "
                 "Use --force to overwrite.")
    if not args.cleaning.exists():
        sys.exit(f"{relative(args.cleaning)} not found; build the cleaned collection first "
                 "(scripts/build_text_collections.py).")

    queries = load_queries(args.queries)
    qrels = read_qrels(args.qrels)
    cleaning = load_cleaning_config(args.cleaning)

    # Only paragraphs that could become examples need their raw text.
    wanted = {
        doc_id
        for query in queries
        for doc_id, relevance in qrels.get(query.query_id, {}).items()
        if relevance >= settings["min_relevance"]
    }
    print(f"Reading {len(wanted):,} paragraphs judged >= {settings['min_relevance']} from {relative(args.data)}...")
    raw_paragraphs = load_raw_paragraphs(args.data, wanted)
    print(f"  found {len(raw_paragraphs):,} of {len(wanted):,}")

    pool = build_pool(queries, qrels, raw_paragraphs, cleaning, settings)
    pool_sizes = Counter(candidate["label"] for candidate in pool)
    print(f"Candidate pool: {len(pool):,} of {len(queries):,} Train queries")
    for label in LABELS:
        print(f"  {label}: {pool_sizes[label]:,}")

    try:
        examples = draw_examples(pool, settings["per_label"], settings["seed"])
    except ValueError as error:
        sys.exit(str(error))

    # Printed in full so they can be read before anything depends on them.
    for example in examples:
        print(f"\n[{example['label']}] query {example['query_id']}: {example['query']}")
        print(f"  paragraph {example['doc_id']} ({len(example['text'].split())} words):")
        print(textwrap.indent(textwrap.fill(example["text"], width=88), "    "))

    output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": config["prompt_version"],
        "settings": settings,
        "inputs": {
            "queries": relative(args.queries),
            "qrels": relative(args.qrels),
            "cleaning": relative(args.cleaning),
        },
        "counts": {
            "queries": len(queries),
            "paragraphs_requested": len(wanted),
            "paragraphs_found": len(raw_paragraphs),
            "pool": {label: pool_sizes[label] for label in LABELS},
        },
        "examples": examples,
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\nWrote {len(examples)} examples to {relative(output)}")


if __name__ == "__main__":
    main()