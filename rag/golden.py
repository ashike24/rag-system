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


class GoldenBuilder:
    def __init__(self, llm, retriever=None, cache_file: Path = CANDIDATES_FILE, check_k: int = 8):
        self.llm, self.retriever, self.cache_file, self.check_k = llm, retriever, cache_file, check_k
        self.done: dict[tuple[str, str], dict] = {}
        if cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.done[(rec["type"], rec["chunk_id"])] = rec

    def _ask(self, system: str, user: str) -> dict:
        return parse_json(self.llm.chat(system, user, json_mode=True, max_tokens=200).text)

    def _save(self, rec: dict) -> dict:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.done[(rec["type"], rec["chunk_id"])] = rec
        return rec

    def answerable(self, chunk: dict) -> dict:
        rec = {"type": "answerable", "chunk_id": chunk["id"], "paper_id": chunk["paper_id"],
               "page": chunk["page"], "status": "kept", "question": "", "answer": ""}
        draft = self._ask(prompts.QGEN_SYSTEM,
                          prompts.QGEN_USER.format(title=chunk["title"], text=chunk["text"]))
        rec["question"] = str(draft.get("question", "")).strip()
        rec["answer"] = str(draft.get("answer", "")).strip()
        if not rec["question"] or not rec["answer"]:
            rec["status"] = "no_question"
        elif not is_standalone(rec["question"]):
            rec["status"] = "not_standalone"
        else:
            check = self._ask(prompts.VERIFY_SYSTEM,
                              prompts.VERIFY_USER.format(text=chunk["text"], question=rec["question"]))
            if check.get("answerable") is not True:
                rec["status"] = "failed_verification"
        return self._save(rec)

    def near_miss(self, chunk: dict) -> dict:
        rec = {"type": "unanswerable", "chunk_id": chunk["id"], "paper_id": chunk["paper_id"],
               "page": chunk["page"], "status": "kept", "question": "", "answer": ""}
        draft = self._ask(prompts.NEARMISS_SYSTEM,
                          prompts.NEARMISS_USER.format(title=chunk["title"], text=chunk["text"]))
        rec["question"] = str(draft.get("question", "")).strip()
        if not is_standalone(rec["question"]):
            rec["status"] = "not_standalone" if rec["question"] else "no_question"
        else:
            hits = self.retriever.retrieve(rec["question"], mode="hybrid+rerank", k=self.check_k)
            check = self._ask(prompts.CORPUS_CHECK_SYSTEM,
                              prompts.CORPUS_CHECK_USER.format(question=rec["question"],
                                                               sources=format_sources(hits)))
            if check.get("answered") is not False:
                rec["status"] = "answered_in_corpus"
        return self._save(rec)

    def run(self, answer_chunks: list[dict], nearmiss_chunks: list[dict], log=print,
            targets: tuple[int, int] | None = None) -> list[dict]:
        """Process chunks, near-miss ones spread among the answerable ones so a run stopped
        early still has both kinds. With targets=(answerable, near-miss), stop once that
        many questions of each kind have been kept."""
        jobs = interleave([("answerable", c) for c in answer_chunks],
                          [("unanswerable", c) for c in nearmiss_chunks])
        for i, (kind, chunk) in enumerate(jobs, start=1):
            if targets and self._kept("answerable") >= targets[0] \
                    and self._kept("unanswerable") >= targets[1]:
                log(f"Reached {targets[0]} answerable and {targets[1]} near-miss questions; stopping.")
                break
            if (kind, chunk["id"]) in self.done:
                continue
            if targets and self._kept(kind) >= targets[kind == "unanswerable"]:
                continue  # enough of this kind; spend the time on the other one
            rec = self.answerable(chunk) if kind == "answerable" else self.near_miss(chunk)
            log(f"[{i}/{len(jobs)}] {kind:12s} {rec['status']:20s} {rec['question'][:70]}")
        return list(self.done.values())

    def _kept(self, kind: str) -> int:
        return sum(r["type"] == kind and r["status"] == "kept" for r in self.done.values())


def interleave(first: list, second: list) -> list:
    """Spread `second` evenly through `first`."""
    if not second:
        return list(first)
    step = max(1, len(first) // len(second))
    out, j = [], 0
    for i, item in enumerate(first, start=1):
        out.append(item)
        if i % step == 0 and j < len(second):
            out.append(second[j])
            j += 1
    return out + second[j:]

def assemble(records: list[dict], n_answerable: int = 120, n_unanswerable: int = 30,
             seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    kept = {kind: [r for r in records if r["type"] == kind and r["status"] == "kept"]
            for kind in ("answerable", "unanswerable")}
    chosen = (rng.sample(kept["answerable"], min(n_answerable, len(kept["answerable"])))
              + rng.sample(kept["unanswerable"], min(n_unanswerable, len(kept["unanswerable"]))))
    return [{"id": f"g{i:03d}", "type": r["type"], "question": r["question"],
             "answer": r["answer"], "source_chunk": r["chunk_id"] if r["type"] == "answerable" else None,
             "paper_id": r["paper_id"], "page": r["page"]}
            for i, r in enumerate(chosen, start=1)]


def filter_stats(records: list[dict]) -> dict:
    stats: dict[str, dict[str, int]] = {}
    for r in records:
        stats.setdefault(r["type"], {}).setdefault(r["status"], 0)
        stats[r["type"]][r["status"]] += 1
    return stats


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_review_sheet(golden: list[dict], chunks_by_id: dict, path: Path = REVIEW_FILE,
                       n: int = 40, seed: int = SEED) -> None:
    """A random sample to check by hand in Excel: fill the verdict column with keep or drop."""
    sample = random.Random(seed).sample(golden, min(n, len(golden)))
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig opens cleanly in Excel
        writer = csv.writer(f)
        writer.writerow(["id", "type", "question", "gold_answer", "source_text", "verdict", "note"])
        for g in sorted(sample, key=lambda g: g["id"]):
            source = chunks_by_id[g["source_chunk"]]["text"] if g["source_chunk"] else ""
            writer.writerow([g["id"], g["type"], g["question"], g["answer"], source, "", ""])


def apply_review(golden_path: Path = GOLDEN_FILE, review_path: Path = REVIEW_FILE,
                 summary_path: Path = REVIEW_SUMMARY) -> dict:
    """Drop the questions marked 'drop' and record how many passed the review."""
    with review_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    verdicts = {r["id"]: r["verdict"].strip().lower() for r in rows}
    missing = [i for i, v in verdicts.items() if v not in ("keep", "drop")]
    if missing:
        raise ValueError(f"Fill the verdict column with keep or drop for: {', '.join(missing)}")
    dropped = {i for i, v in verdicts.items() if v == "drop"}
    golden = [g for g in read_jsonl(golden_path) if g["id"] not in dropped]
    write_jsonl(golden, golden_path)
    summary = {"reviewed": len(verdicts), "kept": len(verdicts) - len(dropped),
               "dropped": sorted(dropped), "golden_size": len(golden)}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
