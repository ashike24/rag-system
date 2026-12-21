"""Command line entry point.

  python main.py embed "some text"      show the vector for a piece of text
  python main.py ask "your question"    retrieve + rerank the best chunks
  python main.py eval                   score retrieval with and without reranking
  python main.py corpus-search          pick ~50 arXiv papers and list their titles
  python main.py corpus                 download, extract and chunk those papers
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
