import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalAnswerGenerator:
    """Lazy-loading local Hugging Face instruction-model generator."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load(self):
        if self.model is not None:
            return

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # CPU is the safest default for broad compatibility. Users with a
        # supported GPU can configure device_map through their own setup.
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
        )
        self.model.eval()

    def _generate(self, messages, max_new_tokens):
        self.load()
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def check_relevance(self, question, retrieved_chunks):
        if not retrieved_chunks:
            return False

        passages = "\n\n".join(
            f"[{number}] {item['text']}"
            for number, item in enumerate(retrieved_chunks, start=1)
        )
        response = self._generate(
            [
                {
                    "role": "system",
                    "content": (
                        "Decide whether at least one passage contains useful "
                        "evidence for answering the question. Reply with exactly "
                        "YES or NO."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nPassages:\n{passages}",
                },
            ],
            max_new_tokens=8,
        )
        words = response.strip().upper().split(maxsplit=1)
        verdict = words[0].strip(".,:;!?") if words else ""
        if verdict not in {"YES", "NO"}:
            raise ValueError(f"Unexpected relevance-check response: {response!r}")
        return verdict == "YES"

    def rewrite_query(self, question, previous_query, retrieved_chunks):
        passages = "\n\n".join(
            f"[{number}] {item['text']}"
            for number, item in enumerate(retrieved_chunks, start=1)
        )
        response = self._generate(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the search query to retrieve passages that "
                        "contain evidence for the original question. Use concise "
                        "search terms. Return only the rewritten query."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original question: {question}\n"
                        f"Previous search query: {previous_query}\n"
                        f"Retrieved passages:\n{passages or '(none)'}"
                    ),
                },
            ],
            max_new_tokens=80,
        )
        rewritten_query = response.strip().strip("\"'")
        if not rewritten_query:
            raise ValueError("The language model returned an empty search query.")
        return rewritten_query

    def answer(self, question, retrieved_chunks, max_new_tokens=220):
        if not retrieved_chunks:
            return "I could not find relevant text in the indexed documents."

        context_parts = []
        for number, item in enumerate(retrieved_chunks, start=1):
            context_parts.append(
                f"[{number}] Source: {item['source']}, page {item['page']}\n"
                f"{item['text']}"
            )
        context = "\n\n".join(context_parts)

        return self._generate(
            [
                {
                    "role": "system",
                    "content": (
                        "Answer using only the supplied document context. "
                        "If the context does not contain the answer, say there is "
                        "not enough information in the documents. Do not invent "
                        "facts. Refer to source numbers when possible."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
            max_new_tokens=max_new_tokens,
        )
