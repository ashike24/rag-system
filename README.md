# Agentic RAG over arXiv Papers, with an Evaluation

A fully local Retrieval-Augmented Generation system that answers questions from research papers, cites its sources, and refuses when the papers do not contain the answer. Four pipeline designs are compared on the same questions, so each added step has to show what it is worth.

- **Corpus**: 49 arXiv papers (25 on physics-informed neural networks, 24 on machine-learning weather forecasting) split into 3,157 chunks.
- **Hardware**: everything runs on a laptop with a 4 GB RTX 2050, using models served by Ollama.

## How it works

```
question
   |
   +--> BM25 (keywords) -------+
   |                           +--> Reciprocal Rank Fusion --> cross-encoder rerank --> top 5
   +--> bge-small (vectors) ---+                                                          |
                                                                                          v
        +---------------- rewrite the query, once <---- none relevant ---- LLM grades the chunks
        |                                                                                 |
        +--> search and grade again --> still none: refuse                            relevant
                                                                                          v
                                                                          answer with [n] citations
```

The four pipelines switch these steps on one at a time:

| Pipeline | Retrieval | Grades chunks | Rewrites the query |
|---|---|---|---|
| naive | vectors only | no | no |
| hybrid | BM25 + vectors + rerank | no | no |
| hybrid+grade | BM25 + vectors + rerank | yes | no |
| agentic | BM25 + vectors + rerank | yes | yes, once |

All four can also refuse at the answer step, when the model says the sources are insufficient.

| Role | Model |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Grading chunks, rewriting, answering | `qwen2.5:3b` |
| Writing golden questions, judging answers | `llama3.1:8b` |

## How the evaluation works

1. **Golden set**: `llama3.1:8b` writes a question and short answer from a sampled chunk, then a second call checks that the chunk really answers it. Near-miss questions are on a paper's topic but should have no answer in the corpus; one is kept only if the model finds no answer in the top 8 passages from hybrid search. Filter counts are in [`build_stats.json`](data/golden/build_stats.json).
2. **Answers**: every pipeline answers the same questions with `qwen2.5:3b` at temperature 0.
3. **Grades**: `llama3.1:8b` marks each answer correct, partial or incorrect against the reference. Refusals are graded by rule.
4. **Statistics**: 95% bootstrap confidence intervals, plus paired differences against the naive pipeline.

## Run it (Windows PowerShell)

Needs Python 3.10+, Git and [Ollama](https://ollama.com).

```powershell
ollama pull qwen2.5:3b
ollama pull llama3.1:8b
.\run.ps1 setup                  # create .venv and install packages
.\run.ps1 corpus                 # download, extract and chunk the papers
.\run.ps1 answer "question"      # answer with the agentic pipeline, with sources
.\run.ps1 compare "question"     # top 3 chunks from each retrieval mode
.\run.ps1 golden quick           # 30 answerable + 10 near-miss questions
.\run.ps1 evaluate 30            # run and grade all 4 pipelines on 30 questions
```

`golden` and `evaluate` save as they go, so they resume if stopped. If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` first.

## Project structure

```
rag/
  arxiv.py, corpus.py       pick and download the papers
  pdf_text.py, paper_chunker.py   PDF text -> overlapping 180-word chunks
  hybrid.py                 BM25, dense, RRF fusion and reranking
  embedder.py, reranker.py  embedding model and cross-encoder
  agentic.py                the 4 pipelines: grade, rewrite, answer, refuse
  llm.py, prompts.py        Ollama client and all prompts
  golden.py                 builds the golden question set
  judge.py                  LLM judge, blind review sheet, agreement
  benchmark.py              runs and scores the pipelines
data/
  corpus/papers.json        the selected arXiv papers
  golden/                   golden set, candidate log, review sheet
  eval/                     answers, grades and results
main.py, run.ps1            command line interface
```

## Version 1: retrieval on a small help-center corpus

The project began as a retrieval-only pipeline (MiniLM embeddings plus reranking) over a sample knowledge base. It still runs with `.\run.ps1 ask "question"` and `.\run.ps1 eval`; its results are in [`results/eval_report.md`](results/eval_report.md).
