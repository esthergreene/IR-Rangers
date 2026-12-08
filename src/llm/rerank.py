import torch
from src.llm.generate import ChatGenerator

class LLMReranker:
    """Uses the LLM to figure out how relevant each passage is."""

    def __init__(self, config):
        model_config = config["model"]

        self.generator = ChatGenerator(model_name=model_config["name"], revision=model_config["revision"], dtype=model_config["dtype"])
        self.model = self.generator.model
        self.tokenizer = self.generator.tokenizer
        self.system_prompt = config["prompt"]["system"]
        self.batch_size = config["inference"]["batch_size"]
        self.max_length = config["inference"]["max_length"]
        self.tokenizer.padding_side = "left"

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # for finding token IDs
        self.label_ids = []

        for label in ["0", "1", "2"]:
            tokens = self.tokenizer.encode(label, add_special_tokens=False,)

            if len(tokens) != 1:
                raise ValueError(f"Label {label} is not a single token.")

            self.label_ids.append(tokens[0])

    def build_prompt(self, query, passage):

        def format_prompt(text):
            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": (
                        f"Query: {query}\n\n"
                        f"Passage: {text}\n\n"
                        "Relevance score:"
                    ),
                },
            ]

            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # so this part shortens longer passages if they're too long,
        # keeping the query, instructions, and final scoring prompt together. 
        passage_tokens = self.tokenizer.encode(passage, add_special_tokens=False,)[:self.max_length]

        while True:
            text = self.tokenizer.decode(passage_tokens, skip_special_tokens=True,)
            prompt = format_prompt(text)
            length = len(self.tokenizer.encode(prompt, add_special_tokens=False,))

            if length <= self.max_length:
                return prompt

            if not passage_tokens:
                raise ValueError("Query and instructions exceed max_length.")

            excess = length - self.max_length
            passage_tokens = passage_tokens[:max(0, len(passage_tokens) - excess)]

    @torch.inference_mode()
    def score_batch(self, query, passages):
        prompts = [
            self.build_prompt(query, passage)
            for passage in passages
        ]

        inputs = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt",).to(self.model.device)
        outputs = self.model(**inputs, use_cache=False,)
        logits = outputs.logits[:, -1, self.label_ids]
        probabilities = torch.softmax(logits.float(), dim=-1)
        scores = (probabilities[:, 1] + 2 * probabilities[:, 2])

        return scores.cpu().tolist()

    def score(self, query, passages):
        scores = []

        for start in range(0, len(passages), self.batch_size):
            batch = passages[start:start + self.batch_size]

            scores.extend(self.score_batch(query, batch))

        return scores