"""Re-order retrieved chunks with a cross-encoder that reads query + chunk together."""
from .chunker import Chunk

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[tuple[Chunk, float]],
               top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk, _ in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda item: -item[1])
        return [(chunk, float(score)) for (chunk, _), score in ranked[:top_k]]

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance score of each text for the query (higher is better)."""
        if not texts:
            return []
        scores = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(x) for x in scores]
