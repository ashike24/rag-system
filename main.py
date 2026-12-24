"""Command line entry point.

  python main.py embed "some text"      show the vector for a piece of text
  python main.py ask "your question"    retrieve + rerank the best chunks
  python main.py eval                   score retrieval with and without reranking
  python main.py corpus-search          pick ~50 arXiv papers and list their titles
  python main.py corpus                 download, extract and chunk those papers
  python main.py search "question"      hybrid search + reranking over the papers
  python main.py search "q" --compare   top 3 from each of the 4 retrieval modes
  python main.py answer "question"      answer from the papers with the agentic pipeline
  python main.py golden [--quick]       build the golden question set (resumes if stopped)
  python main.py golden-review          apply your keep/drop review from review.csv
  python main.py judge "q" "ref" "ans"  grade one answer against a reference answer
  python main.py evaluate [--limit N]   run all 4 pipelines on the golden set and grade them
  python main.py judge-review           write a blind sheet to hand-check the judge
  python main.py judge-agreement        compare your hand labels with the judge
"""
import argparse
import os
from pathlib import Path

KB_PATH = Path("data/knowledge_base.md")
EVAL_PATH = Path("data/eval_set.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini RAG system")
    sub = parser.add_subparsers(dest="command", required=True)
    p_embed = sub.add_parser("embed", help="show the embedding of a text")
    p_embed.add_argument("text")
    p_ask = sub.add_parser("ask", help="retrieve chunks for a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--k", type=int, default=5)
    p_ask.add_argument("--no-rerank", action="store_true")
    p_eval = sub.add_parser("eval", help="run the retrieval evaluation")
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.add_argument("--no-rerank", action="store_true")
    sub.add_parser("corpus-search", help="pick the arXiv papers and list them")
    sub.add_parser("corpus", help="download and chunk the papers")
    p_search = sub.add_parser("search", help="search the paper corpus")
    p_search.add_argument("query")
    p_search.add_argument("--mode", default="hybrid+rerank",
                          choices=["bm25", "dense", "hybrid", "hybrid+rerank"])
    p_search.add_argument("--k", type=int, default=5)
    p_search.add_argument("--compare", action="store_true",
                          help="show the top 3 from every retrieval mode")
    p_answer = sub.add_parser("answer", help="answer a question from the papers")
    p_answer.add_argument("question")
    p_answer.add_argument("--pipeline", default="agentic",
                          choices=["naive", "hybrid", "hybrid+grade", "agentic"])
    p_golden = sub.add_parser("golden", help="build the golden question set")
    p_golden.add_argument("--quick", action="store_true",
                          help="stop at 30 answerable and 10 near-miss questions")
    sub.add_parser("golden-review", help="apply the hand review in data/golden/review.csv")
    p_judge = sub.add_parser("judge", help="grade one answer against a reference answer")
    p_judge.add_argument("question")
    p_judge.add_argument("reference")
    p_judge.add_argument("answer")
    p_eval2 = sub.add_parser("evaluate", help="run and grade all pipelines on the golden set")
    p_eval2.add_argument("--limit", type=int, default=None, help="only the first N questions (a trial run)")
    sub.add_parser("judge-review", help="write a blind sheet to hand-check the judge")
    sub.add_parser("judge-agreement", help="compare your hand labels with the judge")
    args = parser.parse_args()
    if os.name == "nt":
        os.system("")  # turn on coloured output in the Windows console

    if args.command == "corpus-search":
        from rag.corpus import PAPERS_FILE, select_papers
        papers = select_papers()
        for i, p in enumerate(papers, start=1):
            print(f"{i:2d}. [{p['topic']}] {p['id']}  {p['title']}")
        print(f"\n{len(papers)} papers saved to {PAPERS_FILE}")
        return
    if args.command == "corpus":
        from rag.corpus import CHUNKS_FILE, build_corpus
        stats = build_corpus()
        print(f"\n{stats['papers']} papers -> {stats['chunks']} chunks in {CHUNKS_FILE}")
        if stats["failed"]:
            print(f"Skipped: {', '.join(stats['failed'])}")
        return

    if args.command == "search":
        from rag.corpus import load_chunks
        from rag.embedder import PAPER_MODEL, Embedder
        from rag.hybrid import MODES, HybridRetriever
        from rag.reranker import Reranker
        retriever = HybridRetriever(load_chunks(), Embedder(PAPER_MODEL), Reranker())
        for mode in (MODES if args.compare else (args.mode,)):
            print(f"\n=== {mode} ===")
            for rank, c in enumerate(retriever.retrieve(args.query, mode=mode,
                                                        k=3 if args.compare else args.k), 1):
                print(f"#{rank} [{c['id']}] page {c['page']}  score={c['score']:.3f}")
                print(f"   {c['title']}")
                print(f"   {c['text'][:220]}...")
        return

    if args.command == "answer":
        import urllib.error
        from rag.agentic import PIPELINES, AgenticRAG
        from rag.corpus import load_chunks
        from rag.embedder import PAPER_MODEL, Embedder
        from rag.hybrid import HybridRetriever
        from rag.llm import OllamaClient
        from rag.reranker import Reranker
        retriever = HybridRetriever(load_chunks(), Embedder(PAPER_MODEL), Reranker())
        rag = AgenticRAG(retriever, OllamaClient(), PIPELINES[args.pipeline])
        try:
            result = rag.run(args.question)
        except urllib.error.URLError:
            print("Could not reach Ollama. Open the Ollama app (or run 'ollama serve') and try again.")
            return
        print(f"\nPipeline: {args.pipeline}")
        for step in result.trace:
            print(f"  - {step}")
        print(f"\nAnswer:\n{result.answer}")
        if result.cited_chunks:
            by_id = retriever.by_id
            print("\nSources:")
            for i, cid in enumerate(result.cited_chunks, 1):
                print(f"  {cid}  {by_id[cid]['title']} (page {by_id[cid]['page']})")
        print(f"\n{result.llm_calls} LLM calls, {result.prompt_tokens + result.completion_tokens} tokens, "
              f"{result.seconds:.1f} s")
        return

    if args.command == "golden":
        import json
        from rag import golden as g
        from rag.corpus import load_chunks
        from rag.embedder import PAPER_MODEL, Embedder
        from rag.hybrid import HybridRetriever
        from rag.llm import JUDGE_MODEL, OllamaClient
        from rag.reranker import Reranker
        chunks = load_chunks()
        answer_chunks = g.sample_chunks(chunks, per_paper=3)
        nearmiss_chunks = g.sample_chunks(chunks, per_paper=1, seed=g.SEED + 1,
                                          exclude={c["id"] for c in answer_chunks})
        if args.quick:  # few near-miss drafts survive the corpus check, so add spare chunks
            used = {c["id"] for c in answer_chunks + nearmiss_chunks}
            nearmiss_chunks += g.sample_chunks(chunks, per_paper=3, seed=g.SEED + 2, exclude=used)
        print(f"{len(answer_chunks)} chunks for answerable questions, "
              f"{len(nearmiss_chunks)} for near-miss questions. Safe to stop with Ctrl+C and rerun.")
        retriever = HybridRetriever(chunks, Embedder(PAPER_MODEL), Reranker())
        builder = g.GoldenBuilder(OllamaClient(JUDGE_MODEL), retriever)
        targets = (30, 10) if args.quick else None
        records = builder.run(answer_chunks, nearmiss_chunks, targets=targets)
        golden = g.assemble(records, *targets) if targets else g.assemble(records)
        g.write_jsonl(golden, g.GOLDEN_FILE)
        g.write_review_sheet(golden, {c["id"]: c for c in chunks})
        stats = g.filter_stats(records)
        (g.GOLDEN_DIR / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"\nFilter results: {json.dumps(stats)}")
        n_ans = sum(x["type"] == "answerable" for x in golden)
        print(f"Golden set: {len(golden)} questions ({n_ans} answerable, {len(golden) - n_ans} near-miss)"
              f" -> {g.GOLDEN_FILE}")
        print(f"Review sheet: {g.REVIEW_FILE} (fill the verdict column with keep or drop)")
        return
    if args.command == "golden-review":
        from rag.golden import apply_review
        summary = apply_review()
        print(f"Reviewed {summary['reviewed']}: kept {summary['kept']}, dropped {len(summary['dropped'])}. "
              f"Golden set now has {summary['golden_size']} questions.")
        return

    if args.command == "judge":
        from rag.judge import Judge
        from rag.llm import JUDGE_MODEL, OllamaClient
        question = {"type": "answerable", "question": args.question, "answer": args.reference}
        grade = Judge(OllamaClient(JUDGE_MODEL)).grade(question, args.answer, refused=False)
        print(f"{grade['verdict']}: {grade['reason']}")
        return

    if args.command == "evaluate":
        from rag import benchmark as b
        from rag.corpus import load_chunks
        from rag.embedder import PAPER_MODEL, Embedder
        from rag.golden import GOLDEN_FILE, read_jsonl
        from rag.hybrid import HybridRetriever
        from rag.judge import Judge
        from rag.llm import ANSWER_MODEL, JUDGE_MODEL, OllamaClient
        from rag.reranker import Reranker
        golden = b.question_order(read_jsonl(GOLDEN_FILE), args.limit)
        print(f"{len(golden)} questions x 4 pipelines. Safe to stop with Ctrl+C and rerun.")
        retriever = HybridRetriever(load_chunks(), Embedder(PAPER_MODEL), Reranker())
        print("\nPhase 1 of 2: answering")
        runs = b.run_answers(golden, retriever, OllamaClient(ANSWER_MODEL))
        print("\nPhase 2 of 2: grading")
        graded = b.grade_all(runs, Judge(OllamaClient(JUDGE_MODEL)))
        b.write_report(b.summarize(graded))
        print("\n" + b.RESULTS_MD.read_text(encoding="utf-8"))
        print(f"Saved to {b.RESULTS_MD} and {b.RESULTS_JSON}")
        return
    if args.command in ("judge-review", "judge-agreement"):
        import json
        from rag.benchmark import GRADED_FILE
        from rag.golden import read_jsonl
        from rag.judge import EVAL_DIR, JUDGE_REVIEW, export_judge_review, judge_agreement
        graded = read_jsonl(GRADED_FILE)
        if args.command == "judge-review":
            export_judge_review(graded)
            print(f"Open {JUDGE_REVIEW} in Excel and fill the last column with correct, partial "
                  "or incorrect. Then run judge-agreement.")
        else:
            result = judge_agreement(graded)
            (EVAL_DIR / "judge_agreement.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Judge vs you on {result['n']} answers: {100 * result['agreement']:.1f}% agreement, "
                  f"Cohen's kappa {result['kappa']:.2f}")
        return

    from rag.embedder import Embedder
    embedder = Embedder()

    if args.command == "embed":
        vector = embedder.embed([args.text])[0]
        preview = ", ".join(f"{v:.2f}" for v in vector[:3])
        print(f"{args.text!r} -> [{preview}, ...]  ({len(vector)} dimensions)")
        return

    from rag.retriever import Retriever
    retriever = Retriever(KB_PATH, embedder)
    reranker = None
    if not args.no_rerank:
        from rag.reranker import Reranker
        reranker = Reranker()

    if args.command == "ask":
        pool = retriever.retrieve(args.question, k=20)
        results = reranker.rerank(args.question, pool, top_k=args.k) if reranker else pool[:args.k]
        for rank, (chunk, score) in enumerate(results, start=1):
            star = " *" if rank == 1 else ""
            print(f"\n#{rank} [{chunk.id}] score={score:.3f}{star}\n{chunk.text}")
    else:
        from rag.evaluate import run_eval
        run_eval(retriever, reranker, EVAL_PATH, k=args.k)


if __name__ == "__main__":
    main()
