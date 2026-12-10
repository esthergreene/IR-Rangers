import csv
from pathlib import Path

from ranx import Qrels, Run, evaluate
from src.common.queries import load_queries
from scripts.run_rerank import load_baseline


def main():
    queries = load_queries(Path("data/raw/Study.json"))
    output = []

    for collection in ["paper", "paragraph"]:

        baseline = load_baseline(
            Path(f"runs/IRRangers_{collection}_bm25_verify_study.tsv")
        )

        reranked = load_baseline(
            Path(f"runs/IRRangers_{collection}_rerank_study.tsv")
        )

        # get the relevance judgments for each query
        qrels = {}

        with open(f"data/raw/Study_{collection}_qrel.tsv") as f:
            for line in f:
                qid, _, doc_id, grade = line.split()
                qrels.setdefault(qid, {})[doc_id] = int(grade)

        changes = []

        for query in queries:
            qid = query.query_id

            # evaluate each query on its own
            judgments = Qrels({qid: qrels[qid]})

            scores = []

            for results in [baseline, reranked]:
                run = Run({
                    qid: {
                        doc: score
                        for doc, rank, score in results[qid]
                    }
                })

                scores.append(
                    float(evaluate(judgments, run, "ndcg@5"))
                )

            old, new = scores
            change = new - old

            changes.append((qid, old, new, change))

            output.append([
                collection, qid, query.text,
                old, new, change
            ])

        changes.sort(key=lambda x: x[3], reverse=True)

        print(f"\n{collection.upper()}")
        print("Improved:", sum(c[3] > 1e-9 for c in changes))
        print("Declined:", sum(c[3] < -1e-9 for c in changes))
        print("Unchanged:", sum(abs(c[3]) <= 1e-9 for c in changes))

        print("\nTop 3 improvements:")
        for row in changes[:3]:
            print(row)

        print("\nTop 3 declines:")
        for row in reversed(changes[-3:]):
            print(row)

    # save our individual query scores for later analysis
    path = Path("results/rerank_per_query.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "collection", "query_id", "query",
            "bm25_ndcg5", "rerank_ndcg5", "change"
        ])
        writer.writerows(output)

    print(f"\nSaved {len(output)} query results to {path}")


if __name__ == "__main__":
    main()
