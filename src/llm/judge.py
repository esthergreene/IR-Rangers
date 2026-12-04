import pandas as pd

## Part I
## Load the qrel files from part 1 and part 2 and making them into a single dataframe

qrel_1 = pd.read_csv("./annotation/IRRangers_qrel_part1_test.tsv",
    sep=r"\s+", 
    names=["query_id", "iteration", "doc_id", "relevance"],
    dtype={"query_id": str, "iteration": str, "doc_id": str, "relevance": int},
)
qrel_1 = qrel_1.drop(columns=["iteration"])
qrel_1['model_used'] = 'BM25'

qrel_2 = pd.read_csv("./annotation/IRRangers_qrel_part2_test.tsv",
    sep=r"\s+", 
    names=["query_id", "iteration", "doc_id", "relevance"],
    dtype={"query_id": str, "iteration": str, "doc_id": str, "relevance": int},
)
qrel_2 = qrel_2.drop(columns=["iteration"])
qrel_2['model_used'] = 'Sparse'

combined_qrel = pd.concat([qrel_1, qrel_2], ignore_index=True)

is_dup = combined_qrel.duplicated(subset=["query_id", "doc_id"], keep=False)
combined_qrel.loc[is_dup, 'model_used'] = 'both'
combined_qrel = combined_qrel.drop_duplicates(subset=["query_id", "doc_id"], keep="first")

