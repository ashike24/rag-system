"""Turn text into vector embeddings, e.g. chunk -> [0.12, -0.48, 0.91, ...]."""
import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PAPER_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # BGE models expect an instruction in front of short search queries
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        """Return L2-normalised float32 vectors, shape (len(texts), dim)."""
        vectors = self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                    show_progress_bar=progress)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([self.query_prefix + query])[0]
