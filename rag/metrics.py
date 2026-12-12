"""Retrieval evaluation metrics: is the right chunk in the top k?"""


def first_hit_rank(texts: list[str], answer_contains: str) -> int | None:
    """1-based rank of the first chunk containing the answer text, else None."""
    needle = answer_contains.lower()
    for rank, text in enumerate(texts, start=1):
        if needle in text.lower():
            return rank
    return None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None) / len(ranks)
