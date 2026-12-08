"""
Generate query2doc pseudo-passages with an open-weights LLM.

For each query, the LLM writes a passage that answers it, prompted with the system 
instruction from config/query2doc.yaml and the few-shot examples from 
scripts/select_fewshot.py. Decoding is greedy, so reruns give the same text.

Writes to generated_queries/ (part of the submission):
    query2doc_<set>.jsonl     one line per query: the query, the generated passage, 
                              tokens generated, whether it hit max_new_tokens, and 
                              seconds taken
    query2doc_manifest.json   model, exact weights (commit), settings, and per-set counts 

Each line is written as soon as its passage is generated, so an interrupted run 
picks up where it stopped. The model loads once for all query sets. 

Needs HF_HOME set (model downloads go to netstore, not the home directory) and a GPU. 
Delete the model from $HF_HOME once all sets are done.

Usage, from the repository root:
    python scripts/generate_query2doc.py --limit-queries 3      # quick check
    python scripts/generate_query2doc.py                        # Study and Test
    python scripts/generate_query2doc.py --queries study --force
"""
import argparse 
import json 
import os 
import sys 
import time 
from datetime import datetime, timezone 
from pathlib import Path 

import yaml 

REPO_ROOT = Path(__file__).resolve().parents[1] 
sys.path.insert(0, str(REPO_ROOT))

from src.common.queries import load_queries # noqa: E402
from src.llm.generate import ChatGenerator # noqa: E402
from src.query2doc.prompt import build_messages, load_fewshot_examples # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "query2doc.yaml"
QUERY_FILES = {"train": "Train.json", "study": "Study.json", "test": "Test.json"}

def parse_args():
    parser = argparse.ArgumentParser(description="Generate query2doc passages with an LLM.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="query2doc config (default: config/query2doc.yaml)")
    parser.add_argument("--queries", nargs="+", choices=sorted(QUERY_FILES), default=["study", "test"], help="Query sets to generate for (default: study test)")
    parser.add_argument("--limit-queries", type=int, default=None, help="Only the first N queries of each set (for quick checks)")
    parser.add_argument("--force", action="store_true", help="Discard existing passages for these sets and start over")
    return parser.parse_args()

def passages_path(output_dir, query_set):
    return output_dir / f"query2doc_{query_set}.jsonl"

def read_done(path, prompt_version):
    """
    Return the passages already written to a file, keyed by query ID. 

    A line cut off by an interrupted write is dropped and the file rewritten without 
    it, so new lines are only ever appended after valid ones. Exits if the files holds 
    passages from a different prompt_version.
    """
    if not path.exists():
        return {}
    done, damaged = {}, False
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try: 
                record = json.loads(line)
            except json.JSONDecodeError:
                damaged = True 
                continue 
            done[record["query_id"]] = record 
    if damaged:
        print(f"  dropped a damaged line from {path.name}")
        with open(path, "w", encoding="utf-8") as f:
            for record in done.values():
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    versions = {record["prompt_version"] for record in done.values()}
    if versions - {prompt_version}:
        sys.exit(f"{path.name} has passages from prompt_version {sorted(versions)}, but the config " 
                 f"says {prompt_version}. Use --force to start over.")
    return done

def summarize(records):
    """Counts for the manifest, over every passage in a set (including resumed ones)."""
    num = len(records)
    return {
        "passages": num, 
        "hit_limit": sum(record["hit_limit"] for record in records), 
        "mean_tokens": round(sum(record["num_tokens"] for record in records) / 
                             num, 1) if num else 0, 
        "generation_seconds": round(sum(record["seconds"] for record in records), 1),
    }

def main():
    args = parse_args()
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set; point it at your netstore folder so the model " 
                 "is not downloaded to your home directory.")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    prompt_version = config["prompt_version"]
    system_prompt = config["prompt"]["system"]
    max_new_tokens = config["generation"]["max_new_tokens"]
    output_dir = REPO_ROOT / config["output_dir"]
    fewshot_path = output_dir / "fewshot_examples.json"

    fewshot_version, examples = load_fewshot_examples(fewshot_path)
    if fewshot_version != prompt_version:
        sys.exit(f"{fewshot_path.name} was drawn under prompt version {fewshot_version}, " 
                 f"but the config says {prompt_version}. Rerun scripts/select_fewshot.py --force.")

    # Work out what is left before loading the model, so a finished run exits fast 
    done_by_set, todo = {}, {}
    for query_set in args.queries:
        path = passages_path(output_dir, query_set)
        if args.force and path.exists():
            path.unlink()
        queries = load_queries(RAW_DIR / QUERY_FILES[query_set])
        if args.limit_queries:
            queries = queries[: args.limit_queries]
        done_by_set[query_set] = read_done(path, prompt_version)
        todo[query_set] = [query for query in queries if query.query_id not in done_by_set[query_set]]
        print(f"{query_set}: {len(done_by_set[query_set]):,} done, {len(todo[query_set]):,} to generate")

    if not any(todo.values()):
        print("Nothing to generate.")
        return 

    model = config["model"]
    print(f"\nLoading {model['name']} (revision {model['revision']})...")
    generator = ChatGenerator(model["name"], model["revision"], model["dtype"])
    print(f"  on {generator.info['device']}, commit {generator.info['commit']}")

    for query_set, queries in todo.items():
        if not queries:
            continue 
        print(f"\nGenerating {len(queries):,} {query_set} passages...")
        start = time.perf_counter() 
        with open(passages_path(output_dir, query_set), "a", encoding="utf-8") as f:
            for number, query in enumerate(queries, start=1):
                query_start = time.perf_counter()
                reply = generator.generate(build_messages(system_prompt, examples, query.text), max_new_tokens)
                record = {
                    "query_id": query.query_id,
                    "label": query.label,
                    "query": query.text,
                    "passage": reply.text,
                    "num_tokens": reply.num_tokens,
                    "hit_limit": reply.hit_limit,
                    "seconds": round(time.perf_counter() - query_start, 2),
                    "prompt_version": prompt_version,
                }
                # Written and flushed per query: an interruption loses at most one passage.
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush() 
                done_by_set[query_set][query.query_id] = record 

                if number == 1 or number % 25 == 0 or number == len(queries):
                    per_query = (time.perf_counter() - start) / number 
                    print(f"  {number:,} / {len(queries):,} ({per_query:.1f}s per query)")

    # Merge into any existing manifest, so generating one set keeps the others' entries.
    manifest_path = output_dir / "query2doc_manifest.json"
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("prompt_version") != prompt_version:
            manifest = {}
    manifest.update({
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), 
        "prompt_version": prompt_version, 
        "model": generator.info, 
        "max_new_tokens": max_new_tokens, 
        "system_prompt": system_prompt, 
        "fewshot_examples": f"{config['output_dir']}/{fewshot_path.name}", 
    })
    query_sets = manifest.setdefault("query_sets", {})
    for query_set in args.queries:
        query_sets[query_set] = summarize(list(done_by_set[query_set].values()))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\nWrote {manifest_path.relative_to(REPO_ROOT)}")
    print("When every set is done, delete the model: "
          f"rm -rf \"$HF_HOME/hub/models--{model['name'].replace('/', '--')}\"")


if __name__ == "__main__":
    main()