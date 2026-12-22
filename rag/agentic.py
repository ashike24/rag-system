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

