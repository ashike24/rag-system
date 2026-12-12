# RAG System: Embeddings, Retrieval Evaluation and Reranking

A small, fully local Retrieval-Augmented Generation (RAG) retrieval pipeline, built and run from PowerShell.

## Problem statement

Build the retrieval half of a RAG system and prove that it works with numbers:

1. **Vector embeddings**: split a knowledge base into chunks and turn each chunk into a vector, e.g. `chunk -> [0.12, -0.48, 0.91, ...]`.
2. **Retrieval**: for a user question, find the most similar chunks using cosine similarity.
3. **Retrieval evaluation**: on a labelled question set, check whether the right chunk is in the top 5 (hit@k, MRR).
4. **Reranking**: re-score the retrieved candidates with a cross-encoder so the best chunk moves to rank 1, and measure the gain.

## How it works

```
knowledge_base.md
      |  chunker.py        one chunk per paragraph, tagged with its section
      v
   chunks  --embedder.py-->  vectors (all-MiniLM-L6-v2, 384 dims)  --> index/ (cached)
                                   |
question --embedder.py--> vector --+--> vector_store.py: top 20 by cosine similarity
                                   |
                                   v
                     reranker.py: cross-encoder (ms-marco-MiniLM-L-6-v2) -> top 5
                                   |
                                   v
                 evaluate.py: is the answer chunk in the top 5? hit@1/3/5, MRR
```

| Stage | Model / method | Why |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, fast on CPU, good quality |
| Retrieval | Dot product of normalised vectors (cosine) | Exact search, enough for small corpora |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reads question and chunk together, so it ranks more precisely |
| Evaluation | hit@k, Mean Reciprocal Rank | "Right chunk in the top 5?" as a number |
