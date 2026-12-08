"""
Building the chat prompt for query2doc generation.

The prompt is a system instruction, then each few-shot example as a user turn 
(the Train query) and an assistant turn (its relevant paragraph), then the query 
to expand as the last user turn. This is the same messages format as the one-shot 
example from class; the model's chat template turns it into text.

Usage:
    from src.query2doc.prompt import build_messages, load_fewshot_examples
    prompt_version, examples = load_fewshot_examples("generated_queries/fewshot_examples.json")
    messages = build_messages(system_prompt, examples, "How do ...?")
"""
import json 

# Examples and the real query share one format, so the last turn looks like the ones before it.
QUESTION_TEMPLATE = "Question: {query}"

def format_question(query_text):
    """Return the user turn for one query."""
    return QUESTION_TEMPLATE.format(query=query_text.strip())

def load_fewshot_examples(path):
    """
    Read the examples chosen by scripts/select_fewshot.py.

    Args:
        path (str or Path): Path to fewshot_examples.json
    
    Returns:
        tuple of (str, list of dict): The prompt_version the examples were chosen 
        under, and the examples in file order (Easy, Medium, Hard).
    """
    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)
    return record["prompt_version"], record["examples"]

def build_messages(system_prompt, examples, query_text):
    """
    Build the chat messages for one query.

    Args:
        system_prompt (str): The prompt.system text from config/query2doc.yaml.
        examples (list of dict): Few-shot examples with "query" and "text".
        query_text (str): The query to write a passage for.

    Returns:
        list of dict: Messages with "role" and "content", ready for the tokenizer's 
        chat template.
    """
    messages = [{"role": "system", "content": system_prompt.strip()}]
    for example in examples:
        messages.append({"role": "user", "content": format_question(example["query"])})
        messages.append({"role": "assistant", "content": example["text"]})
    messages.append({"role": "user", "content": format_question(query_text)})
    return messages