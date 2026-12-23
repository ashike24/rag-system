"""Build the golden set used to score every pipeline.

Answerable questions: the judge model writes one question per sampled chunk, then a
second call checks that the chunk really answers it, so we know where the answer is.
Near-miss questions: questions on a paper's topic that the passage does not answer;
kept only if a search of the whole corpus finds no passage that answers them either.

Every processed chunk is logged to candidates.jsonl, so an interrupted run resumes
where it stopped and the drop counts for each filter are kept for the report.
"""
import csv
import json
import random
import re
from pathlib import Path

from . import prompts
from .agentic import format_sources
from .llm import parse_json

GOLDEN_DIR = Path("data/golden")
CANDIDATES_FILE = GOLDEN_DIR / "candidates.jsonl"
GOLDEN_FILE = GOLDEN_DIR / "golden_set.jsonl"
REVIEW_FILE = GOLDEN_DIR / "review.csv"
REVIEW_SUMMARY = GOLDEN_DIR / "review_summary.json"
SEED = 7
NOT_STANDALONE = re.compile(
    r"\b(this|the) (paper|passage|study|article|work|text|section)\b|\bthe authors\b"
    r"|\b(figure|fig\.|table|eq\.|equation) ?\d", re.I)


def usable(chunk: dict) -> bool:
    """Skip chunks that are mostly equations, numbers or broken PDF text."""
    words = chunk["text"].split()
    alpha = sum(w.strip(".,;:()").isalpha() for w in words) / max(len(words), 1)
    return len(words) >= 120 and alpha >= 0.6


def sample_chunks(chunks: list[dict], per_paper: int, seed: int = SEED,
                  exclude: set[str] = frozenset()) -> list[dict]:
    """Up to `per_paper` usable chunks from every paper, chosen with a fixed seed."""
    rng = random.Random(seed)
    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        if usable(c) and c["id"] not in exclude:
            by_paper.setdefault(c["paper_id"], []).append(c)
    picked = []
    for paper_id in sorted(by_paper):
        pool = by_paper[paper_id]
        picked += rng.sample(pool, min(per_paper, len(pool)))
    return picked


def is_standalone(question: str) -> bool:
    return (question.endswith("?") and len(question.split()) >= 5
            and not NOT_STANDALONE.search(question))

