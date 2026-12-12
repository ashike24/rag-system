"""Build (or load) the index and fetch the most similar chunks for a query."""
import hashlib
from pathlib import Path

from .chunker import Chunk, chunk_markdown
from .embedder import Embedder
from .vector_store import VectorStore

INDEX_DIR = Path("index")


class Retriever:
    def __init__(self, kb_path: Path, embedder: Embedder):
        self.embedder = embedder
        text = kb_path.read_text(encoding="utf-8")
        fingerprint = hashlib.sha256((embedder.model_name + text).encode()).hexdigest()
        store = VectorStore.load(INDEX_DIR, fingerprint)
        if store is None:
            chunks = chunk_markdown(text)
            vectors = embedder.embed([c.text for c in chunks])
            store = VectorStore(chunks, vectors)
            store.save(INDEX_DIR, fingerprint)
        self.store = store

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        query_vector = self.embedder.embed([query])[0]
        return self.store.search(query_vector, k)
