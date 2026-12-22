"""Hybrid retrieval over the paper corpus.

Four modes, so the evaluation can compare them:
  bm25           keyword search only
  dense          embedding search only
  hybrid         both, merged with Reciprocal Rank Fusion (RRF)
  hybrid+rerank  hybrid, then a cross-encoder re-orders the top candidates
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")
INDEX_DIR = Path("index/papers")
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = set("""a an and are as at be by can for from has have how in into is it its of on or
such that the their then there these this to was we were what when which while with""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def chunk_text(chunk: dict) -> str:
    """What gets indexed: the paper title gives each chunk its context."""
    return f"{chunk['title']}. {chunk['text']}"


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked id lists: each list adds 1 / (k + rank) to an id's score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class BM25Index:
    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi
        self.ids = [c["id"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(chunk_text(c)) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


class DenseIndex:
    """Chunk embeddings, cached on disk and rebuilt only when chunks or model change."""

    def __init__(self, chunks: list[dict], embedder, cache_dir: Path = INDEX_DIR):
        self.ids = [c["id"] for c in chunks]
        self.embedder = embedder
        digest = hashlib.sha256(embedder.model_name.encode())
        for c in chunks:
            digest.update(chunk_text(c).encode())
        fingerprint = digest.hexdigest()

        vec_path, meta_path = cache_dir / "vectors.npy", cache_dir / "meta.json"
        if meta_path.exists() and vec_path.exists() and \
                json.loads(meta_path.read_text())["fingerprint"] == fingerprint:
            self.vectors = np.load(vec_path)
        else:
            print(f"Embedding {len(chunks)} chunks with {embedder.model_name} (one-time)...")
            self.vectors = embedder.embed([chunk_text(c) for c in chunks], progress=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(vec_path, self.vectors)
            meta_path.write_text(json.dumps({"fingerprint": fingerprint,
                                             "model": embedder.model_name}))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.vectors @ self.embedder.embed_query(query)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


class HybridRetriever:
    def __init__(self, chunks: list[dict], embedder, reranker=None,
                 pool: int = 30, cache_dir: Path = INDEX_DIR):
        self.by_id = {c["id"]: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embedder, cache_dir)
        self.reranker = reranker
        self.pool = pool  # candidates each method contributes before fusion / reranking

    def retrieve(self, query: str, mode: str = "hybrid+rerank", k: int = 5) -> list[dict]:
        """Top-k chunks as dicts with an added 'score' field."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "bm25":
            ranked = self.bm25.search(query, k)
        elif mode == "dense":
            ranked = self.dense.search(query, k)
        else:
            fused = reciprocal_rank_fusion([
                [cid for cid, _ in self.bm25.search(query, self.pool)],
                [cid for cid, _ in self.dense.search(query, self.pool)],
            ])
            if mode == "hybrid":
                ranked = fused[:k]
            else:
                if self.reranker is None:
                    raise ValueError("hybrid+rerank needs a reranker")
                candidates = [cid for cid, _ in fused[:self.pool]]
                scores = self.reranker.score(query, [chunk_text(self.by_id[c]) for c in candidates])
                ranked = sorted(zip(candidates, scores), key=lambda item: -item[1])[:k]
        return [{**self.by_id[cid], "score": score} for cid, score in ranked]
