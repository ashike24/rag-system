import numpy as np
import pytest

from rag.hybrid import HybridRetriever, reciprocal_rank_fusion, tokenize

CHUNKS = [
    {"id": "p1#000", "paper_id": "p1", "title": "PINN training", "page": 1,
     "text": "adaptive loss weighting speeds up physics-informed training"},
    {"id": "p2#000", "paper_id": "p2", "title": "GraphCast", "page": 1,
     "text": "graph neural network for medium-range global weather forecasting"},
    {"id": "p3#000", "paper_id": "p3", "title": "Cyclones", "page": 2,
     "text": "tropical cyclone track error over the north indian ocean"},
]
VOCAB = sorted({t for c in CHUNKS for t in tokenize(c["title"] + " " + c["text"])})


class FakeEmbedder:
    """Bag-of-words vectors: deterministic and model-free, good enough for tests."""
    model_name = "fake-bow"

    def __init__(self):
        self.calls = 0

    def embed(self, texts, progress=False):
        self.calls += 1
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                if tok in VOCAB:
                    out[row, VOCAB.index(tok)] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def embed_query(self, query):
        return self.embed([query])[0]


class FakeReranker:
    """Prefers chunks that mention 'cyclone', to prove the reranker changes the order."""

    def score(self, query, texts):
        return [10.0 if "cyclone" in t.lower() else 0.0 for t in texts]


def test_tokenize_keeps_hyphenated_words_and_drops_stopwords():
    assert tokenize("The Physics-Informed loss of a PINN") == ["physics-informed", "loss", "pinn"]


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [cid for cid, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[-1][0] in ("c", "d")


def test_rrf_scores():
    fused = dict(reciprocal_rank_fusion([["a"], ["a"]], k=60))
    assert fused["a"] == pytest.approx(2 / 61)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_weather_chunk(tmp_path, mode):
    r = HybridRetriever(CHUNKS, FakeEmbedder(), cache_dir=tmp_path)
    assert r.retrieve("global weather forecasting", mode=mode, k=1)[0]["id"] == "p2#000"


def test_reranker_reorders_candidates(tmp_path):
    r = HybridRetriever(CHUNKS, FakeEmbedder(), reranker=FakeReranker(), cache_dir=tmp_path)
    top = r.retrieve("weather forecasting", mode="hybrid+rerank", k=3)
    assert top[0]["id"] == "p3#000"


def test_unknown_mode_raises(tmp_path):
    r = HybridRetriever(CHUNKS, FakeEmbedder(), cache_dir=tmp_path)
    with pytest.raises(ValueError):
        r.retrieve("x", mode="magic")


def test_embeddings_are_cached(tmp_path):
    HybridRetriever(CHUNKS, FakeEmbedder(), cache_dir=tmp_path)
    second = FakeEmbedder()
    HybridRetriever(CHUNKS, second, cache_dir=tmp_path)
    assert second.calls == 0
