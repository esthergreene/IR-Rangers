import re
import pandas as pd
from tqdm.auto import tqdm
from datasets import load_dataset
from huggingface_hub import InferenceClient, notebook_login

tqdm.pandas()  # load tqdm's pandas support
pd.set_option("display.max_colwidth", None)

notebook_login()

repo_id = "mistralai/Mixtral-8x7B-Instruct-v0.1"

llm_client = InferenceClient(
    model=repo_id,
    timeout=120,
)

# Test your LLM client
# llm_client.text_generation(prompt="How are you today?", max_new_tokens=20)

## Part I
## Load the qrel files from part 1 and part 2 and making them into a single dataframe
## Change to study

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

## Part II 
## Creating a prompt for the LLM to judge the relevance of the sample paragraph to the user query
JUDGE_PROMPT = """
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

combined_qrel["llm_judge"] = combined_qrel.progress_apply(
    lambda x: llm_client.text_generation(
        prompt=JUDGE_PROMPT.format(query=x["query_id"], paragraph=x["doc_id"]),
        max_new_tokens=1000,
    ),
    axis=1,
)

def extract_judge_score(paragraph: str, split_str: str = "Relevance Score:") -> int:
    try:
        if split_str in paragraph:
            score = paragraph.split(split_str)[1]
        else:
            score = paragraph
        digit_groups = [el.strip() for el in re.findall(r"\d+(?:\.\d+)?", score)]
        return float(digit_groups[0])
    except Exception as e:
        print(e)
        return None


combined_qrel["llm_judge_score"] = combined_qrel["llm_judge"].apply(extract_judge_score)
# Rescale the score given by the LLM on the same scale as the human score
combined_qrel["llm_judge_score"] = (combined_qrel["llm_judge_score"] / 10) + 1


print("Correlation between LLM-as-a-judge and the human raters:")
print(f"{combined_qrel['llm_judge_score'].corr(combined_qrel['human_score'], method='pearson'):.3f}")