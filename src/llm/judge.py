"""
LLM-as-a-judge for relevance (Part 3).

Asks an open-weights chat model to grade each (query, document) pair in the
Study QRELs on the same 0/1/2 scale as the human judges, then measures how
well the model agrees with them. Based on the Hugging Face cookbook recipe:
https://huggingface.co/learn/cookbook/en/llm_judge

Run from the repository root on a GPU server:
    python -m src.llm.judge
"""
import json
import re

import pandas as pd
from tqdm.auto import tqdm

from src.common.paragraphs import load_paragraph_texts
from src.common.queries import load_queries
from src.llm.generate import ChatGenerator

tqdm.pandas()  # load tqdm's pandas support
pd.set_option("display.max_colwidth", None)

# We load the team's Qwen model locally with ChatGenerator, which decodes
# greedily: the same prompt always gives the same answer.
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"  # same as config/query2doc.yaml
judge = ChatGenerator(MODEL_NAME, revision=MODEL_REVISION)

# Set to a small number (e.g., 20) for a quick test; None judges every pair.
LIMIT = None

## Part I
## Load the Study QRELs (the human judgments the LLM will be compared with)
paper_qrel = pd.read_csv("./data/raw/Study_paper_qrel.tsv",
    sep=r"\s+",
    names=["query_id", "iteration", "doc_id", "relevance"],
    dtype={"query_id": str, "iteration": str, "doc_id": str, "relevance": int},
)
paper_qrel = paper_qrel.drop(columns=["iteration"])

paragraph_qrel = pd.read_csv("./data/raw/Study_paragraph_qrel.tsv",
    sep=r"\s+",
    names=["query_id", "iteration", "doc_id", "relevance"],
    dtype={"query_id": str, "iteration": str, "doc_id": str, "relevance": int},
)
paragraph_qrel = paragraph_qrel.drop(columns=["iteration"])

if LIMIT is not None:
    paper_qrel = paper_qrel.head(LIMIT)
    paragraph_qrel = paragraph_qrel.head(LIMIT)

# These lookups map each ID to its text.
query_text = {q.query_id: q.text for q in load_queries("./data/raw/Study.json")}

# Cleaned paragraph text (the same text the Part 2 neural models read). Only the
# judged paragraphs are loaded, since the whole collection takes several GB.
paragraph_text = load_paragraph_texts(
    "./data/processed_neural/paragraphs.jsonl",
    doc_ids=paragraph_qrel["doc_id"].unique(),
)

# A whole paper does not fit in a 3B model's prompt, so a paper is judged by its
# title and abstract (the same fields the search interface shows).
def load_paper_texts(path, doc_ids):
    wanted = set(doc_ids)
    texts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            paper = json.loads(line)
            if paper["doc_id"] in wanted:
                texts[paper["doc_id"]] = f"Title: {paper['title']}\nAbstract: {paper['abstract']}"
    return texts

paper_text = load_paper_texts("./data/processed/papers.jsonl", paper_qrel["doc_id"].unique())

## Part II
## Creating a prompt for the LLM to judge the relevance of the sample paragraph to the user query
## Need to have two different prompts, one for paragraphs and one for papers
JUDGE_PROMPT_PARAGRAPH = """
You will be given a user_query and sample_paragraph couple.
Your task is to provide a 'total rating' scoring how well the sample_paragraph answers the user concerns expressed in the user_query.
Give your answer as a integer on a scale of 0 to 2, where 0 means that the sample_paragraph does not answer the user_query, 1 is the sample_paragraph partial answers the user_query, and 2 the sample_paragraph fully answers the user_query.

Provide your feedback as follows:

Feedback:::
Relevance Score: (your score, as a integer of either 0, 1, or 2)

Now here are the query and paragraph.

Query: {query}
Paragraph: {paragraph}

Feedback:::
Relevance Score: """

JUDGE_PROMPT_PAPER = """
You will be given a user_query and sample_paper couple.
Your task is to provide a 'total rating' scoring how well the sample_paper answers the user concerns expressed in the user_query.
Give your answer as a integer on a scale of 0 to 2, where 0 means that the sample_paper does not answer the user_query, 1 is the sample_paper partial answers the user_query, and 2 the sample_paper fully answers the user_query.

Provide your feedback as follows:

Feedback:::
Relevance Score: (your score, as a integer of either 0, 1, or 2)

Now here are the query and paper.

Query: {query}
Paper: {paper}

Feedback:::
Relevance Score: """

# A system message now asks for the digit alone,
# and 32 tokens leave room for the echoed lines if the model still adds them.
# (1000 tokens, as in the cookbook, would only waste time.)
SYSTEM_PROMPT = "You are a relevance judge. Reply with only the relevance score: a single digit, 0, 1, or 2."

def ask_judge(prompt):
    """Send one prompt to the model and return its reply text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return judge.generate(messages, max_new_tokens=32).text

paragraph_qrel["llm_judge"] = paragraph_qrel.progress_apply(
    lambda x: ask_judge(JUDGE_PROMPT_PARAGRAPH.format(
        query=query_text[x["query_id"]],
        paragraph=paragraph_text[x["doc_id"]],
    )),
    axis=1,
)

paper_qrel["llm_judge"] = paper_qrel.progress_apply(
    lambda x: ask_judge(JUDGE_PROMPT_PAPER.format(
        query=query_text[x["query_id"]],
        paper=paper_text[x["doc_id"]],
    )),
    axis=1,
)

# Returns an int, or None if no score was found.
def extract_judge_score(answer: str, split_str: str = "Relevance Score:") -> int | None:
    try:
        if split_str in answer:
            score = answer.split(split_str)[1]
        else:
            score = answer
        digit_groups = re.findall(r"\b[012]\b", score)
        return int(digit_groups[0])
    except IndexError:
        # No score in the reply. Show the raw reply so the cause is visible.
        print(f"No score found in answer: {answer!r}")
        return None

paragraph_qrel["llm_judge_score"] = paragraph_qrel["llm_judge"].apply(extract_judge_score)
paper_qrel["llm_judge_score"] = paper_qrel["llm_judge"].apply(extract_judge_score)

# A few raw answers next to the parsed scores, to check the parser by eye.
print(paragraph_qrel[["llm_judge", "llm_judge_score", "relevance"]].head(5))

# Keep the raw answers and scores, so the comparison can be redone without
# running the model again.
paragraph_qrel.to_csv("./results/llm_judge_study_paragraph.tsv", sep="\t", index=False)
paper_qrel.to_csv("./results/llm_judge_study_paper.tsv", sep="\t", index=False)


## Part III
## Compare the LLM-as-a-judge score with the human raters' scores
# Grades are ordered categories (0 < 1 < 2), not measurements, so Pearson
# correlation is not the right fit. The standard measures are:
#   - exact agreement: the share of pairs where the LLM gives the human's grade
#   - weighted Cohen's kappa: agreement corrected for chance, where a 0-vs-2
#     disagreement counts more than a 0-vs-1 one. "quadratic" weights the
#     penalty by the squared distance between grades. 1 is perfect agreement,
#     0 is no better than chance.
#   - a confusion matrix: rows are human grades, columns are LLM grades, so it
#     shows where the judge goes wrong (e.g. too generous with grade 2).
from sklearn.metrics import cohen_kappa_score  # installed with sentence-transformers

GRADES = [0, 1, 2]

for name, qrel in [("Paragraph", paragraph_qrel), ("Paper", paper_qrel)]:
    print(f"\n===== {name} =====")
    # The QRELs may not contain every grade (the Train QRELs have no 0s). If a
    # grade is missing, kappa and the matrix can only test the grades present.
    print("Human grades in the Study QRELs:", qrel["relevance"].value_counts().sort_index().to_dict())
    print(f"Unparseable answers: {qrel['llm_judge_score'].isna().sum()}")

    scored = qrel.dropna(subset=["llm_judge_score"])
    human = scored["relevance"].astype(int)
    llm = scored["llm_judge_score"].astype(int)
    print("LLM grades:", llm.value_counts().sort_index().to_dict())

    print(f"Exact agreement: {(human == llm).mean():.3f}")
    print(f"Weighted Cohen's kappa (quadratic): {cohen_kappa_score(human, llm, labels=GRADES, weights='quadratic'):.3f}")
    print(f"Pearson correlation: {human.corr(llm, method='pearson'):.3f}")

    confusion = pd.crosstab(human, llm, rownames=["human"], colnames=["LLM"])
    confusion = confusion.reindex(index=GRADES, columns=GRADES, fill_value=0)  # show all three grades
    print(confusion)
    confusion.to_csv(f"./results/llm_judge_confusion_{name.lower()}.tsv", sep="\t")
