"""Self-correcting RAG: grade what was retrieved, rewrite the query if needed, refuse if
the sources still fall short. Each step can be switched off, which gives the 4 pipeline
designs the evaluation compares.
"""
import re
from dataclasses import dataclass, field

from . import prompts
from .llm import parse_json


@dataclass
class PipelineConfig:
    name: str
    retrieval_mode: str = "hybrid+rerank"
    grade: bool = True        # ask the LLM which chunks are relevant
    rewrite: bool = True      # if none are, rewrite the query and search again
    k: int = 5


PIPELINES = {
    "naive": PipelineConfig("naive", retrieval_mode="dense", grade=False, rewrite=False),
    "hybrid": PipelineConfig("hybrid", grade=False, rewrite=False),
    "hybrid+grade": PipelineConfig("hybrid+grade", rewrite=False),
    "agentic": PipelineConfig("agentic"),
}


@dataclass
class RAGResult:
    question: str
    answer: str
    refused: bool
    cited_chunks: list[str]
    used_chunks: list[str]
    queries: list[str]
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    trace: list[str] = field(default_factory=list)


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({c['title']}, page {c['page']}) {c['text']}"
                       for i, c in enumerate(chunks, start=1))


class AgenticRAG:
    def __init__(self, retriever, llm, config: PipelineConfig):
        self.retriever, self.llm, self.config = retriever, llm, config

    def _call(self, result: RAGResult, system: str, user: str, json_mode: bool = False,
              max_tokens: int = 400) -> str:
        response = self.llm.chat(system, user, json_mode=json_mode, max_tokens=max_tokens)
        result.llm_calls += 1
        result.prompt_tokens += response.prompt_tokens
        result.completion_tokens += response.completion_tokens
        result.seconds += response.seconds
        return response.text

    def _grade(self, result: RAGResult, question: str, chunks: list[dict]) -> list[dict]:
        text = self._call(result, prompts.GRADE_SYSTEM,
                          prompts.GRADE_USER.format(question=question, sources=format_sources(chunks)),
                          json_mode=True, max_tokens=60)
        picked = []
        for value in parse_json(text).get("relevant", []):
            try:
                n = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= n <= len(chunks) and chunks[n - 1] not in picked:
                picked.append(chunks[n - 1])
        result.trace.append(f"graded {len(chunks)} chunks: {len(picked)} relevant")
        return picked

    def _rewrite(self, result: RAGResult, question: str) -> str:
        text = self._call(result, prompts.REWRITE_SYSTEM,
                          prompts.REWRITE_USER.format(question=question),
                          json_mode=True, max_tokens=60)
        query = str(parse_json(text).get("query", "")).strip()
        return query or question

    def run(self, question: str) -> RAGResult:
        cfg = self.config
        result = RAGResult(question=question, answer="", refused=False,
                           cited_chunks=[], used_chunks=[], queries=[question])
        chunks = self.retriever.retrieve(question, mode=cfg.retrieval_mode, k=cfg.k)
        result.trace.append(f"retrieved {len(chunks)} chunks ({cfg.retrieval_mode})")

        if cfg.grade:
            relevant = self._grade(result, question, chunks)
            if not relevant and cfg.rewrite:
                query = self._rewrite(result, question)
                result.queries.append(query)
                result.trace.append(f"rewrote query: {query}")
                chunks = self.retriever.retrieve(query, mode=cfg.retrieval_mode, k=cfg.k)
                relevant = self._grade(result, question, chunks)
            if not relevant:
                result.refused, result.answer = True, prompts.REFUSAL
                result.trace.append("refused: no relevant sources")
                return result
            chunks = relevant

        result.used_chunks = [c["id"] for c in chunks]
        answer = self._call(result, prompts.ANSWER_SYSTEM,
                            prompts.ANSWER_USER.format(question=question,
                                                       sources=format_sources(chunks)))
        if answer.strip().upper().startswith(prompts.INSUFFICIENT):
            result.refused, result.answer = True, prompts.REFUSAL
            result.trace.append("refused: model said the sources are insufficient")
            return result

        result.answer = answer
        numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        result.cited_chunks = [chunks[n - 1]["id"] for n in sorted(numbers) if 1 <= n <= len(chunks)]
        result.trace.append(f"answered citing {len(result.cited_chunks)} chunks")
        return result
