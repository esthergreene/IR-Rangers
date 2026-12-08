"""
Reading TREC QREL files (relevance judgments).

Each line is "query_id 0 doc_id relevance", where relevance is 0 (not relevant), 
1 (partially relevant), or 2 (relevant). Query and document IDs stay strings so 
they match the IDs in query files and TREC run files.

Usage:
    from src.common.qrels import read_qrels
    qrels = read_qrels("data/raw/Train_paragraph_qrel.tsv")
    qrels["17"]  # {"2409.10230_35": 2, "2408.02148_9": 1}
"""
from collections import defaultdict

def read_qrels(path):
    """
    Load a TREC QREL file.

    Args:
        path (str or Path): Path to the QREL file.

    Returns:
        dict: query_id -> {doc_id: relevance}, with relevance as an int.
    """
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            query_id, _, doc_id, relevance = line.split()
            qrels[query_id][doc_id] = int(relevance)
    return dict(qrels)
