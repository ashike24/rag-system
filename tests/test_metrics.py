from rag.metrics import first_hit_rank, hit_at_k, mean_reciprocal_rank


def test_first_hit_rank():
    texts = ["nothing here", "the ANSWER is 42", "answer again"]
    assert first_hit_rank(texts, "answer is 42") == 2
    assert first_hit_rank(texts, "missing") is None


def test_hit_at_k():
    ranks = [1, 3, None, 6]
    assert hit_at_k(ranks, 1) == 0.25
    assert hit_at_k(ranks, 5) == 0.5


def test_mrr():
    assert mean_reciprocal_rank([1, 2, None, 4]) == (1 + 0.5 + 0.25) / 4
