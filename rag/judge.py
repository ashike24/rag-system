"""Grade pipeline answers against the golden set with a local LLM judge.

Refusals are graded by rule, without an LLM call. Every LLM grade is cached on disk,
keyed by the judge model, prompt version and the exact texts, so reruns are free.
The judge is validated against hand labels with percent agreement and Cohen's kappa.
"""
import csv
import hashlib
import json
import random
from pathlib import Path

from . import prompts
from .llm import parse_json

EVAL_DIR = Path("data/eval")
JUDGE_CACHE = EVAL_DIR / "judge_cache.jsonl"
JUDGE_REVIEW = EVAL_DIR / "judge_review.csv"
LABELS = ("correct", "partial", "incorrect")

# Verdicts, by question type:
#   answerable:   correct | partial | incorrect | refused (counts as an over-refusal)
#   unanswerable: correct_refusal | hallucination


class Judge:
    def __init__(self, llm, cache_file: Path = JUDGE_CACHE):
        self.llm, self.cache_file = llm, cache_file
        self.cache: dict[str, dict] = {}
        self.llm_calls = 0
        if cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["grade"]

    def _key(self, *parts: str) -> str:
        text = "\x1f".join((getattr(self.llm, "model", "?"), prompts.JUDGE_VERSION) + parts)
        return hashlib.sha256(text.encode()).hexdigest()

    def _cached_ask(self, key: str, user: str) -> dict:
        if key not in self.cache:
            reply = self.llm.chat(prompts.JUDGE_SYSTEM, user, json_mode=True, max_tokens=120)
            self.llm_calls += 1
            grade = parse_json(reply.text)
            self.cache[key] = grade
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "grade": grade}, ensure_ascii=False) + "\n")
        return self.cache[key]

    def grade(self, question: dict, answer: str, refused: bool) -> dict:
        """question is a golden-set row; returns {"verdict": ..., "reason": ...}."""
        if question["type"] == "unanswerable":
            if refused:
                return {"verdict": "correct_refusal", "reason": "refused"}
            key = self._key("unanswerable", question["question"], answer)
            raw = self._cached_ask(key, prompts.JUDGE_UNANSWERABLE_USER.format(
                question=question["question"], answer=answer))
            ok = raw.get("admits_unknown") is True
            return {"verdict": "correct_refusal" if ok else "hallucination",
                    "reason": str(raw.get("reason", ""))}

        if refused:
            return {"verdict": "refused", "reason": "refused an answerable question"}
        key = self._key("answerable", question["question"], question["answer"], answer)
        raw = self._cached_ask(key, prompts.JUDGE_ANSWERABLE_USER.format(
            question=question["question"], gold=question["answer"], answer=answer))
        verdict = str(raw.get("verdict", "")).strip().lower()
        return {"verdict": verdict if verdict in LABELS else "incorrect",
                "reason": str(raw.get("reason", ""))}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two raters beyond what chance alone would give (1 = perfect)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def export_judge_review(graded: list[dict], path: Path = JUDGE_REVIEW, n: int = 40,
                        seed: int = 11) -> None:
    """Sample graded answerable rows for hand labelling. The judge's verdict is hidden
    so the hand labels are not influenced by it."""
    pool = [g for g in graded if g["type"] == "answerable" and g["verdict"] in LABELS]
    sample = random.Random(seed).sample(pool, min(n, len(pool)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "question", "reference_answer", "pipeline_answer",
                         "your_verdict (correct / partial / incorrect)"])
        for g in sample:
            writer.writerow([g["row_id"], g["question"], g["gold"], g["answer"], ""])


def judge_agreement(graded: list[dict], path: Path = JUDGE_REVIEW) -> dict:
    """Compare hand labels in the review sheet with the judge's verdicts."""
    by_row = {g["row_id"]: g["verdict"] for g in graded}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))[1:]
    human, judge, missing = [], [], []
    for row in rows:
        label = row[4].strip().lower()
        if label not in LABELS:
            missing.append(row[0])
            continue
        human.append(label)
        judge.append(by_row[row[0]])
    if missing:
        raise ValueError(f"Label these rows with correct, partial or incorrect: {', '.join(missing)}")
    confusion = {h: {j: 0 for j in LABELS} for h in LABELS}
    for h, j in zip(human, judge):
        confusion[h][j] += 1
    return {"n": len(human), "agreement": sum(h == j for h, j in zip(human, judge)) / len(human),
            "kappa": cohen_kappa(human, judge), "confusion_human_by_judge": confusion}
