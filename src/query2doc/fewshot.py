"""
Choosing few-shot examples for query2doc prompts.

An example is a Train query paired with one of its relevant paragraphs.
Candidates are filtered so the examples show clean prose of a reasonable length, 
then a seeded random draw picks per_label examples from each difficulty label.

The math check runs on the raw paragraph text, because the cleaned collection 
(paragraphs.jsonl) already has its math removed. The text shown to the LLM is 
cleaned with clean_for_encoder(), the same cleaning the collection uses.

Usage:
    from src.query2doc.fewshot import build_pool, draw_examples
    pool = build_pool(queries, qrels, raw_paragraphs, cleaning, settings)
    examples = draw_examples(pool, per_label=1, seed=42)
"""
import json
import random
from collections import defaultdict
from pathlib import Path
import re

from src.preprocessing.tokenizer import LATEX_COMMAND, MATH_SPAN, clean_for_encoder

# Fixed order, so the seeded draw visits the labels the same way every run
LABELS = ("Easy", "Medium", "Hard")
# Author-year citations survive cleaning (only numeric ones like [12] are removed).
AUTHOR_YEAR_CITATION = re.compile(r"\bet al\b")

def has_math(raw_text):
    """True if the text has inline $...$ math or a LaTeX command like \\alpha."""
    return bool(MATH_SPAN.search(raw_text) or LATEX_COMMAND.search(raw_text))

def letter_fraction(text):
    """Share of non-whitespace characters that are letters (0.0 for empty text)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)

def passes_filters(raw_text, text, settings):
    """
    Check one candidate paragraph against the fewshot filters.

    Args:
        raw_text (str): Paragraph as it appears in the paper JSON (math intact).
        text (str): The same paragraph after clean_for_encoder().
        settings (dict): The fewshot section of config/query2doc.yaml

    Returns:
        bool: True if the paragraph can be used as an example
    """
    if not settings["allow_math"] and has_math(raw_text):
        return False
    if not settings["allow_citations"] and AUTHOR_YEAR_CITATION.search(text):
        return False
    num_words = len(text.split())
    if not settings["min_words"] <= num_words <= settings["max_words"]:
        return False
    return letter_fraction(text) >= settings["min_letter_fraction"]

def load_raw_paragraphs(data_dir, paragraph_ids):
    """
    Read the raw text of the given paragraphs from the paper JSON files.

    Paper files are named <paper_id>.json and paragraph IDs are
    <paper_id>_<number>, so only the papers that hold a requested paragraph
    are opened. Missing or unreadable files are skipped, as in
    build_text_collections.py.

    Args:
        data_dir (str or Path): Folder of paper JSON files (data/raw/JSON Files).
        paragraph_ids (set of str): Paragraph IDs to keep.

    Returns:
        dict: paragraph_id -> raw text. IDs not found in any paper are left out.
    """
    wanted_by_paper = defaultdict(set)
    for paragraph_id in paragraph_ids:
        paper_id = paragraph_id.rsplit("_", 1)[0]
        wanted_by_paper[paper_id].add(paragraph_id)

    raw = {}
    for paper_id in sorted(wanted_by_paper):
        path = Path(data_dir) / f"{paper_id}.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                paper = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        for paragraph_id, text in paper.get("paragraphs", {}).items():
            if paragraph_id in wanted_by_paper[paper_id]:
                raw[paragraph_id] = text
    return raw

def build_pool(queries, qrels, raw_paragraphs, cleaning, settings):
    """
    Build the candidate pool: at most one (query, paragraph) pair per Train query.

    A query's candidates are its paragraphs judged at or above min_relevance that 
    pass the filters. The shortest is kept (ties broken by paragraph ID), so every 
    query appears once and the prompt stays short.

    Args:
        queries (list of Query): Train queries, from load_queries()
        qrels (dict): query_id -> {doc_id: relevance}, from read_qrels()
        raw_paragraphs (dict): paragraph_id -> raw text, from load_raw_paragraphs()
        cleaning (dict): Settings from load_cleaning_config()
        settings (dict): The fewshot selection of config/query2doc.yaml

    Returns:
        list of dict: Candidates with query_id, label, query, doc_id, and text.
    """
    pool = []
    for query in queries:
        if query.label not in LABELS:
            continue
        candidates = []
        for doc_id, relevance in qrels.get(query.query_id, {}).items():
            raw_text = raw_paragraphs.get(doc_id)
            if relevance < settings["min_relevance"] or raw_text is None:
                continue 
            text = clean_for_encoder(raw_text, **cleaning)
            if passes_filters(raw_text, text, settings):
                candidates.append((len(text.split()), doc_id, text)) 
        if candidates:
            _, doc_id, text = min(candidates)
            pool.append({
                "query_id": query.query_id, 
                "label": query.label, 
                "query": query.text, 
                "doc_id": doc_id, 
                "text": text
            })
    return pool 

def draw_examples(pool, per_label, seed): 
    """
    Draw per_label examples from each label with a seeded random generator. 

    Each label's candidates are sorted by query ID before drawing: a seeded draw 
    is only reproducible if the list it draws from is in the same order every run. 

    Args: 
        pool (list of dict): Candidates from build_pool()
        per_label (int): Examples to draw from each label
        seed (int): Random seed
    
    Returns:
        list of dict: The chosen examples, Easy first, then Medium, then Hard.
    
    Raises:
        ValueError: If a label has fewer than per_label candidates
    """
    rng = random.Random(seed)
    examples = [] 
    for label in LABELS:
        candidates = sorted((c for c in pool if c["label"] == label), 
key=lambda c: c["query_id"])
        if len(candidates) < per_label:
            raise ValueError(f"Only {len(candidates)} {label} candidates; loosen the fewshot filters.")
        examples.extend(rng.sample(candidates, per_label))
    return examples