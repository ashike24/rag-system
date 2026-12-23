"""Run every pipeline on the golden set, grade the answers, and report metrics with
95% bootstrap confidence intervals.

Two phases, so the 4 GB GPU never swaps models mid-run:
  1. answers: all pipelines answer all questions with the small answer model
  2. grading: the judge model grades every answer
Both phases save as they go, so an interrupted run resumes where it stopped.
"""
import json
import random
import statistics
from pathlib import Path

from .agentic import PIPELINES, AgenticRAG
from .golden import read_jsonl
from .judge import EVAL_DIR

RUNS_DIR = EVAL_DIR / "runs"
GRADED_FILE = EVAL_DIR / "graded.jsonl"
RESULTS_JSON = EVAL_DIR / "results.json"
RESULTS_MD = EVAL_DIR / "results.md"
SEED = 13
BOOTSTRAP = 2000


def question_order(golden: list[dict], limit: int | None = None) -> list[dict]:
    """A fixed shuffle, so a --limit trial run still mixes both question types."""
    order = sorted(golden, key=lambda q: q["id"])
    random.Random(SEED).shuffle(order)
    return order[:limit] if limit else order


def run_answers(golden: list[dict], retriever, llm, pipelines: dict = PIPELINES,
                runs_dir: Path = RUNS_DIR, log=print) -> dict[str, list[dict]]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, cfg in pipelines.items():
        path = runs_dir / f"{name}.jsonl"
        done = {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}
        rag = AgenticRAG(retriever, llm, cfg)
        todo = [q for q in golden if q["id"] not in done]
        for i, q in enumerate(todo, start=1):
            r = rag.run(q["question"])
            row = {"row_id": f"{name}:{q['id']}", "pipeline": name, "qid": q["id"], "type": q["type"],
                   "question": q["question"], "gold": q["answer"], "source_chunk": q["source_chunk"],
                   "answer": r.answer, "refused": r.refused, "used_chunks": r.used_chunks,
                   "cited_chunks": r.cited_chunks, "queries": r.queries, "llm_calls": r.llm_calls,
                   "tokens": r.prompt_tokens + r.completion_tokens, "seconds": round(r.seconds, 3)}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[q["id"]] = row
            log(f"[{name} {i}/{len(todo)}] {'refused' if r.refused else 'answered'} "
                f"{r.llm_calls} calls {r.seconds:.1f}s  {q['question'][:60]}")
        out[name] = [done[q["id"]] for q in golden]
    return out


def grade_all(runs: dict[str, list[dict]], judge, log=print) -> list[dict]:
    graded = []
    total = sum(len(rows) for rows in runs.values())
    for i, row in enumerate((r for rows in runs.values() for r in rows), start=1):
        calls_before = judge.llm_calls
        g = judge.grade({"type": row["type"], "question": row["question"], "answer": row["gold"]},
                        row["answer"], row["refused"])
        graded.append({**row, **g})
        if judge.llm_calls > calls_before:
            log(f"[grade {i}/{total}] {row['pipeline']:13s} {g['verdict']}")
    GRADED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with GRADED_FILE.open("w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    return graded


def _scores(rows: list[dict]) -> dict[str, list[float]]:
    """Per-question 0/1 (or 0.5) values for each metric, so they can be bootstrapped."""
    ans = [r for r in rows if r["type"] == "answerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in ans if not r["refused"]]
    return {
        "accuracy": [float(r["verdict"] == "correct") for r in ans],
        "lenient_accuracy": [{"correct": 1.0, "partial": 0.5}.get(r["verdict"], 0.0) for r in ans],
        "over_refusal": [float(r["verdict"] == "refused") for r in ans],
        "correct_refusal": [float(r["verdict"] == "correct_refusal") for r in una],
        "hallucination": [float(r["verdict"] == "hallucination") for r in una],
        "evidence_recall": [float(r["source_chunk"] in r["used_chunks"]) for r in ans],
        "citation_hit": [float(r["source_chunk"] in r["cited_chunks"]) for r in answered],
    }


def bootstrap_ci(values: list[float], n: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def paired_diff(a: list[float], b: list[float], n: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """Mean of a - b over the same questions, with a paired bootstrap 95% CI."""
    diffs = [x - y for x, y in zip(a, b)]
    low, high = bootstrap_ci(diffs, n, seed)
    return {"diff": statistics.fmean(diffs), "ci": [low, high],
            "significant": low > 0 or high < 0}


def summarize(graded: list[dict], baseline: str = "naive") -> dict:
    by_pipe: dict[str, list[dict]] = {}
    for g in graded:
        by_pipe.setdefault(g["pipeline"], []).append(g)
    for rows in by_pipe.values():
        rows.sort(key=lambda r: r["qid"])
    report = {"n_answerable": sum(r["type"] == "answerable" for r in by_pipe[baseline]),
              "n_unanswerable": sum(r["type"] == "unanswerable" for r in by_pipe[baseline]),
              "pipelines": {}}
    base_scores = _scores(by_pipe[baseline])
    for name, rows in by_pipe.items():
        scores = _scores(rows)
        seconds = sorted(r["seconds"] for r in rows)
        entry = {metric: {"mean": statistics.fmean(v) if v else float("nan"), "ci": list(bootstrap_ci(v))}
                 for metric, v in scores.items()}
        entry["cost"] = {"llm_calls": statistics.fmean(r["llm_calls"] for r in rows),
                         "tokens": statistics.fmean(r["tokens"] for r in rows),
                         "seconds_mean": statistics.fmean(seconds),
                         "seconds_p50": seconds[len(seconds) // 2],
                         "seconds_p90": seconds[min(len(seconds) - 1, int(0.9 * len(seconds)))]}
        if name != baseline:
            entry["vs_" + baseline] = {m: paired_diff(scores[m], base_scores[m])
                                       for m in ("accuracy", "over_refusal", "correct_refusal")}
        report["pipelines"][name] = entry
    return report


def _pct(m: dict) -> str:
    return f"{100 * m['mean']:.1f}% [{100 * m['ci'][0]:.1f}, {100 * m['ci'][1]:.1f}]"


def render_markdown(report: dict, baseline: str = "naive") -> str:
    lines = [f"# Evaluation results",
             "",
             f"{report['n_answerable']} answerable and {report['n_unanswerable']} near-miss questions. "
             "Values are means with 95% bootstrap confidence intervals.",
             "",
             "| Pipeline | Accuracy | Lenient accuracy | Over-refusal | Correct refusal (near-miss) "
             "| Evidence recall | LLM calls | Tokens | Latency p50 / p90 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, e in report["pipelines"].items():
        c = e["cost"]
        lines.append(f"| {name} | {_pct(e['accuracy'])} | {_pct(e['lenient_accuracy'])} | "
                     f"{_pct(e['over_refusal'])} | {_pct(e['correct_refusal'])} | "
                     f"{_pct(e['evidence_recall'])} | {c['llm_calls']:.2f} | {c['tokens']:.0f} | "
                     f"{c['seconds_p50']:.1f} s / {c['seconds_p90']:.1f} s |")
    lines += ["", f"## Paired differences vs {baseline} (same questions, 95% CI)", "",
              "| Pipeline | Accuracy | Over-refusal | Correct refusal |", "|---|---|---|---|"]
    for name, e in report["pipelines"].items():
        if name == baseline:
            continue
        cells = []
        for m in ("accuracy", "over_refusal", "correct_refusal"):
            d = e["vs_" + baseline][m]
            mark = " *" if d["significant"] else ""
            cells.append(f"{100 * d['diff']:+.1f} pts [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]{mark}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "\\* the 95% CI excludes zero.", ""]
    return "\n".join(lines)


def write_report(report: dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    RESULTS_MD.write_text(render_markdown(report), encoding="utf-8")
