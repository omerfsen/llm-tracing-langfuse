import re


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def context_relevance_score(question: str, retrieved_docs: list[dict]) -> float:
    """Word overlap between question tokens and retrieved document tokens."""
    if not retrieved_docs:
        return 0.0
    q_tokens = _tokenize(question)
    ctx_tokens = _tokenize(" ".join(d["text"] for d in retrieved_docs))
    if not q_tokens:
        return 0.0
    overlap = q_tokens & ctx_tokens
    return round(len(overlap) / len(q_tokens), 3)


def answer_faithfulness_score(answer: str, retrieved_docs: list[dict]) -> float:
    """Word overlap between answer tokens and context tokens."""
    if not retrieved_docs or not answer:
        return 0.0
    ctx_tokens = _tokenize(" ".join(d["text"] for d in retrieved_docs))
    ans_tokens = _tokenize(answer)
    if not ans_tokens:
        return 0.0
    overlap = ans_tokens & ctx_tokens
    return round(len(overlap) / len(ans_tokens), 3)
