"""
Building query2doc expanded queries.

The expanded query is the original query repeated n times followed by the generated 
passage (Wang et al., 2023). BM25 counts a repeated query term once per occurrence 
(src/model/bm25.py), so repeating the query raises the weight of its terms relative 
to the passage's, which keeps the passage from drowning out the query's own words.

Usage: 
    from src.query2doc.expand import expand_query, load_passages 
    passages = load_passages("generated_queries/query2doc_study.jsonl")
    text = expand_query(query.text, passages[query.query_id]["passage"], repeats=5)
"""
import json 


def load_passages(path):
    """
    Read a passages file written by scripts/generate_query2doc.py.

    Args: 
        path (str or Path): Path to a query2doc_<set>.jsonl file.

    Returns: 
        dict: query_id -> the full record (query, passage, num_tokens, ...).
    """
    passages = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            passages[record["query_id"]] = record 
    return passages 

def expand_query(query_text, passage, repeats):
    """
    Return the query repeated `repeats` times, followed by the passage.

    An empty passage gives just the repeated query, which ranks documents 
    exactly like the original query: every term's weight is multiplied by the 
    same factor, so scores scale but the order does not change.

    Args: 
        query_text (str): The original query
        passage (str): The generated passage (may be empty)
        repeats (int): Times to repeat the query, at least 1.
    
    Returns:
        str: The expanded query, ready for the BM25 tokenizer.

    Raises: 
        ValueError: If repeats is less than 1.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}.")
    parts = [query_text.strip()] * repeats
    if passage.strip():
        parts.append(passage.strip())
    return " ".join(parts)