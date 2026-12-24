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

## Results

22 answerable and 8 near-miss questions. Values are means with 95% bootstrap confidence intervals.

| Pipeline | Accuracy | Lenient accuracy | Over-refusal | Correct refusal (near-miss) | Evidence recall | LLM calls | Tokens | Latency p50 / p90 |
|---|---|---|---|---|---|---|---|---|
| naive | 81.8% [63.6, 95.5] | 86.4% [72.7, 97.7] | 4.5% [0.0, 13.6] | 100.0% [100.0, 100.0] | 45.5% [22.7, 68.2] | 1.00 | 1715 | 4.7 s / 6.7 s |
| hybrid | 81.8% [63.6, 95.5] | 86.4% [72.7, 97.7] | 0.0% [0.0, 0.0] | 87.5% [62.5, 100.0] | 90.9% [77.3, 100.0] | 1.00 | 1707 | 5.1 s / 7.9 s |
| hybrid+grade | 72.7% [54.5, 90.9] | 75.0% [56.8, 90.9] | 9.1% [0.0, 22.7] | 75.0% [37.5, 100.0] | 45.5% [22.7, 63.6] | 1.93 | 2523 | 6.8 s / 8.5 s |
| agentic | 72.7% [54.5, 90.9] | 77.3% [59.1, 93.2] | 9.1% [0.0, 22.7] | 87.5% [62.5, 100.0] | 50.0% [27.3, 72.7] | 2.10 | 2686 | 6.2 s / 8.6 s |

### Paired differences vs naive (same questions, 95% CI)

| Pipeline | Accuracy | Over-refusal | Correct refusal |
|---|---|---|---|
| hybrid | +0.0 pts [-18.2, +22.7] | -4.5 pts [-13.6, +0.0] | -12.5 pts [-37.5, +0.0] |
| hybrid+grade | -9.1 pts [-31.8, +18.2] | +4.5 pts [-9.1, +22.7] | -25.0 pts [-62.5, +0.0] |
| agentic | -9.1 pts [-31.8, +18.2] | +4.5 pts [-9.1, +22.7] | -12.5 pts [-37.5, +0.0] |

An asterisk would mark a 95% CI that excludes zero; none does.

Copied from [`data/eval/results.md`](data/eval/results.md); every answer and grade is in [`graded.jsonl`](data/eval/graded.jsonl).

Evidence recall is the share of answerable questions where the chunk the question was written from is among the chunks given to the answer model (after grading, for the pipelines that grade). Latency counts LLM time only, not retrieval.

### Findings

1. **Hybrid search with reranking finds the right evidence far more often.** Evidence recall is 90.9% for hybrid against 45.5% for naive vector search, and the two intervals do not overlap. This metric is computed by rule, so it does not depend on the judge.
2. **That did not show up as higher accuracy.** Naive and hybrid both score 81.8%. No paired difference in accuracy or refusals excludes zero, so this run cannot rank the pipelines on answer quality. Judge errors in naive's favour (see Limitations) also blur the comparison.
3. **Chunk grading by a 3B model loses good evidence.** Adding the grading step drops evidence recall from 90.9% to 45.5%. In two cases (g004, g029) the graded pipelines refused questions that naive and hybrid both answered correctly.
4. **The agentic loop costs more without a measured gain.** It averages 2.10 LLM calls and 2,686 tokens per question against 1.00 and 1,715 for naive, with 72.7% accuracy. The query rewrite ran on only 2 of 30 questions and rescued neither: one ended in a wrong refusal (g029), and the other was a near-miss question (g034).
5. **Grading does make the system refuse outright more often.** On the 8 near-miss questions, naive and hybrid each gave an explicit refusal 2 times, hybrid+grade 6 times and agentic 5 times. The "Correct refusal" column hides this, because the judge also credits answers it reads as admitting the information is missing, and it was too generous in doing so.

## How the evaluation works

1. **Golden set**: `llama3.1:8b` writes a question and short answer from a sampled chunk, then a second call checks that the chunk really answers it. Near-miss questions are on a paper's topic but should have no answer in the corpus; one is kept only if the model finds no answer in the top 8 passages from hybrid search. Filter counts are in [`build_stats.json`](data/golden/build_stats.json).
2. **Answers**: every pipeline answers the same questions with `qwen2.5:3b` at temperature 0.
3. **Grades**: `llama3.1:8b` marks each answer correct, partial or incorrect against the reference. Refusals are graded by rule.
4. **Statistics**: 95% bootstrap confidence intervals, plus paired differences against the naive pipeline.

## Limitations

- **Small scale.** 30 questions (22 answerable, 8 near-miss), so the confidence intervals are wide: one near-miss question is worth 12.5 points.
- **The golden set is not hand-reviewed, and it contains errors.** For example, g035 asks for the spatial resolution of GraphCast and is labelled near-miss, but the GraphCast paper in the corpus does answer it (0.25°). A pipeline that answers it correctly is therefore marked wrong, or credited with a refusal it did not make. Some answerable questions are also too vague to have one right answer, such as g006, "What is the name of the equation being solved in the figures?".
- **The judge is not hand-reviewed, and it makes mistakes.** For g028 the reference is 20057; naive and hybrid both answered 28817, and the judge marked naive correct and hybrid incorrect. For g022 it accepted 0.0065 against a reference of 0.0091. The accuracy figures should be read as rough.
- **The same model wrote the questions and graded the answers.** `llama3.1:8b` did both, so its blind spots affect both sides.
- **Evidence recall is a lower bound.** Chunks overlap and papers repeat facts, so a pipeline can find the answer in a chunk other than the labelled one, as naive did for g014.

## Next steps

- Run the full set of 120 answerable and 30 near-miss questions (`.\run.ps1 golden`, then `.\run.ps1 evaluate`).
- Hand-review the golden set: fill in `data/golden/review.csv`, then run `.\run.ps1 golden-review`.
- Measure how far the judge can be trusted: label the blind sheet from `.\run.ps1 judge-review`, then run `.\run.ps1 judge-agreement` for percent agreement and Cohen's kappa.
- Try a stronger chunk grader, since the 3B grader discards evidence that retrieval had found.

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
