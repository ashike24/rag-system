"""Compare plain vector retrieval with retrieval + reranking on a labelled eval set."""
import json
from datetime import datetime
from pathlib import Path

from .metrics import first_hit_rank, hit_at_k, mean_reciprocal_rank

GREEN, RED, RESET = "\033[92m", "\033[91m", "\033[0m"


def run_eval(retriever, reranker, eval_path: Path, k: int = 5,
             candidates: int = 20, report_path: Path = Path("results/eval_report.md")):
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    modes = {"retrieval only": [], "retrieval + rerank": []}

    for case in cases:
        q, answer = case["question"], case["answer_contains"]
        pool = retriever.retrieve(q, k=candidates)
        plain = [c.text for c, _ in pool[:k]]
        modes["retrieval only"].append(first_hit_rank(plain, answer))
        if reranker is not None:
            reranked = [c.text for c, _ in reranker.rerank(q, pool, top_k=k)]
            modes["retrieval + rerank"].append(first_hit_rank(reranked, answer))
    if reranker is None:
        del modes["retrieval + rerank"]

    rows = []
    for name, ranks in modes.items():
        boxes = " ".join(f"{GREEN}[OK]{RESET}" if r else f"{RED}[X]{RESET}" for r in ranks)
        print(f"\n{name}: right chunk in the top {k}?\n{boxes}")
        row = {"mode": name, "hit@1": hit_at_k(ranks, 1), "hit@3": hit_at_k(ranks, 3),
               f"hit@{k}": hit_at_k(ranks, k), "MRR": mean_reciprocal_rank(ranks)}
        rows.append(row)
        print("  " + "  ".join(f"{key}={val:.2f}" for key, val in row.items() if key != "mode"))

    _write_report(rows, cases, modes, k, report_path)
    print(f"\nReport written to {report_path}")
    return rows


def _write_report(rows, cases, modes, k, report_path: Path):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [h for h in rows[0] if h != "mode"]
    lines = [f"# Evaluation report ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"{len(cases)} questions. A hit means the chunk holding the answer is in the top {k}.", "",
             "| Mode | " + " | ".join(headers) + " |",
             "|---" * (len(headers) + 1) + "|"]
    for row in rows:
        lines.append(f"| {row['mode']} | " + " | ".join(f"{row[h]:.2f}" for h in headers) + " |")
    lines += ["", "## Per question", "", "| # | Question | " + " | ".join(modes) + " |",
              "|---" * (len(modes) + 2) + "|"]
    for i, case in enumerate(cases):
        cells = [str(modes[m][i]) if modes[m][i] else "miss" for m in modes]
        lines.append(f"| {i + 1} | {case['question']} | " + " | ".join(cells) + " |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
