"""A tiny in-memory vector store backed by numpy, saved to disk as .npy + .json."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunker import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        assert len(chunks) == len(vectors), "one vector per chunk"
        self.chunks = chunks
        self.vectors = vectors

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """Cosine similarity search (vectors are normalised, so a dot product)."""
        scores = self.vectors @ query_vector
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, folder: Path, fingerprint: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        meta = {"fingerprint": fingerprint, "chunks": [asdict(c) for c in self.chunks]}
        (folder / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, fingerprint: str):
        meta_path, vec_path = folder / "chunks.json", folder / "vectors.npy"
        if not (meta_path.exists() and vec_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None  # knowledge base or model changed -> rebuild
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(vec_path))
