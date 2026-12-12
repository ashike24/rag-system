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

## Run it (Windows PowerShell)

Needs Python 3.10+ and Git. The first run downloads two small models (about 100 MB).

```powershell
.\run.ps1 setup                                  # create .venv and install packages
.\run.ps1 test                                   # unit tests
.\run.ps1 embed "chunk"                          # chunk -> [0.12, -0.48, 0.91, ...]
.\run.ps1 ask "I forgot my password, what now?"  # top 5 chunks after reranking
.\run.ps1 eval                                   # retrieval vs retrieval + rerank
```

If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` first.

## Project structure

```
rag/
  chunker.py       split markdown into chunks
  embedder.py      text -> normalised vectors
  vector_store.py  numpy vector index, saved to disk
  retriever.py     build/load index, top-k search
  reranker.py      cross-encoder reranking
  metrics.py       hit@k and MRR
  evaluate.py      runs the evaluation and writes results/eval_report.md
data/
  knowledge_base.md  sample help-center docs (fictional "Orbit Notes" app)
  eval_set.json      17 questions with the text their answer chunk must contain
tests/               pytest unit tests
main.py              command line interface
run.ps1              PowerShell runner
```

## Results

Run `.\run.ps1 eval` and the full table is saved to [`results/eval_report.md`](results/eval_report.md).

## Ideas for next steps

- Add the generation step: send the top chunks to an LLM to write the final answer.
- Try hybrid search (BM25 + vectors).
- Swap the numpy index for FAISS or Chroma for larger corpora.
