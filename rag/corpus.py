"""Build the paper corpus: pick papers, download them, extract text and chunk it.

The paper list is frozen in data/corpus/papers.json so every run uses the same
papers. Delete that file to search arXiv again.
"""
import json
from dataclasses import asdict
from pathlib import Path

from . import arxiv
from .paper_chunker import chunk_paper
from .pdf_text import extract_pages

CORPUS_DIR = Path("data/corpus")
PAPERS_FILE = CORPUS_DIR / "papers.json"
PDF_DIR = CORPUS_DIR / "pdfs"
CHUNKS_FILE = CORPUS_DIR / "chunks.jsonl"

QUERIES = {
    "pinn": 'ti:"physics-informed neural network" OR ti:"physics-informed neural networks"',
    "weather": 'abs:"weather forecasting" AND (abs:"foundation model" OR abs:"machine learning")',
}
PER_TOPIC = 25


def select_papers() -> list[dict]:
    if PAPERS_FILE.exists():
        return json.loads(PAPERS_FILE.read_text(encoding="utf-8"))
    papers, seen = [], set()
    for topic, query in QUERIES.items():
        for paper in arxiv.search(query, max_results=PER_TOPIC):
            if paper["id"] not in seen:
                seen.add(paper["id"])
                papers.append({**paper, "topic": topic})
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    PAPERS_FILE.write_text(json.dumps(papers, indent=2), encoding="utf-8")
    return papers


def build_corpus() -> dict:
    papers = select_papers()
    total_chunks, failed = 0, []
    with CHUNKS_FILE.open("w", encoding="utf-8") as out:
        for i, paper in enumerate(papers, start=1):
            try:
                pdf = arxiv.download_pdf(paper["id"], PDF_DIR)
                pages = extract_pages(pdf)
            except Exception as exc:  # one bad PDF should not stop the build
                failed.append(paper["id"])
                print(f"[{i}/{len(papers)}] skipped {paper['id']}: {exc}")
                continue
            chunks = chunk_paper(paper["id"], paper["title"], pages)
            for chunk in chunks:
                out.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            total_chunks += len(chunks)
            print(f"[{i}/{len(papers)}] {paper['id']}: {len(pages)} pages -> {len(chunks)} chunks")
    return {"papers": len(papers) - len(failed), "chunks": total_chunks, "failed": failed}


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
