# RAG System: Embeddings, Retrieval Evaluation and Reranking

A small, fully local Retrieval-Augmented Generation (RAG) retrieval pipeline, built and run from PowerShell.

## Problem statement

Build the retrieval half of a RAG system and prove that it works with numbers:

1. **Vector embeddings**: split a knowledge base into chunks and turn each chunk into a vector, e.g. `chunk -> [0.12, -0.48, 0.91, ...]`.
2. **Retrieval**: for a user question, find the most similar chunks using cosine similarity.
3. **Retrieval evaluation**: on a labelled question set, check whether the right chunk is in the top 5 (hit@k, MRR).
4. **Reranking**: re-score the retrieved candidates with a cross-encoder so the best chunk moves to rank 1, and measure the gain.
