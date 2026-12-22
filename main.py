"""Command line entry point.

  python main.py embed "some text"      show the vector for a piece of text
  python main.py ask "your question"    retrieve + rerank the best chunks
  python main.py eval                   score retrieval with and without reranking
  python main.py corpus-search          pick ~50 arXiv papers and list their titles
  python main.py corpus                 download, extract and chunk those papers
  python main.py search "question"      hybrid search + reranking over the papers
  python main.py search "q" --compare   top 3 from each of the 4 retrieval modes
  python main.py answer "question"      answer from the papers with the agentic pipeline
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
