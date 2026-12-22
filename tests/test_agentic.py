import json

from rag import prompts
from rag.agentic import PIPELINES, AgenticRAG
from rag.llm import LLMResponse, OllamaClient, parse_json

GOOD = {"id": "p1#000", "title": "GraphCast", "page": 7, "text": "GraphCast tracks cyclones well."}
BAD = {"id": "p2#000", "title": "PINNs", "page": 1, "text": "Loss weighting for PINNs."}


class FakeRetriever:
    """Returns BAD for the original question and GOOD for any rewritten query."""

    def __init__(self, first=(BAD,), after_rewrite=(GOOD,)):
        self.first, self.after = list(first), list(after_rewrite)
        self.queries = []

    def retrieve(self, query, mode="hybrid+rerank", k=5):
        self.queries.append(query)
        return self.first if len(self.queries) == 1 else self.after


class FakeLLM:
    """Plays back scripted replies in order and records every prompt."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def chat(self, system, user, json_mode=False, max_tokens=400):
        self.prompts.append(user)
        return LLMResponse(self.replies.pop(0), prompt_tokens=100, completion_tokens=10, seconds=0.5)


def run(pipeline, retriever, replies):
    llm = FakeLLM(replies)
    return AgenticRAG(retriever, llm, PIPELINES[pipeline]).run("How well does GraphCast track cyclones?"), llm


def test_answers_with_citations_mapped_to_chunk_ids():
    result, _ = run("hybrid+grade", FakeRetriever(first=(BAD, GOOD)),
                    ['{"relevant": [2]}', "GraphCast tracks cyclones well [1]."])
    assert not result.refused
    assert result.used_chunks == ["p1#000"] and result.cited_chunks == ["p1#000"]


def test_rewrites_the_query_when_nothing_is_relevant():
    retriever = FakeRetriever()
    result, _ = run("agentic", retriever, ['{"relevant": []}', '{"query": "GraphCast cyclone track error"}',
                                           '{"relevant": [1]}', "It does well [1]."])
    assert retriever.queries == ["How well does GraphCast track cyclones?", "GraphCast cyclone track error"]
    assert result.queries[-1] == "GraphCast cyclone track error"
    assert result.cited_chunks == ["p1#000"]


def test_refuses_when_rewrite_still_finds_nothing():
    result, _ = run("agentic", FakeRetriever(after_rewrite=(BAD,)),
                    ['{"relevant": []}', '{"query": "x"}', '{"relevant": []}'])
    assert result.refused and result.answer == prompts.REFUSAL
    assert result.llm_calls == 3


def test_refuses_when_model_says_insufficient():
    result, _ = run("hybrid", FakeRetriever(first=(GOOD,)), ["INSUFFICIENT"])
    assert result.refused


def test_naive_pipeline_makes_one_call_and_counts_tokens():
    result, llm = run("naive", FakeRetriever(first=(GOOD,)), ["Yes [1]."])
    assert result.llm_calls == 1 and len(llm.prompts) == 1
    assert (result.prompt_tokens, result.completion_tokens, result.seconds) == (100, 10, 0.5)


def test_grader_ignores_out_of_range_and_junk_numbers():
    result, _ = run("hybrid+grade", FakeRetriever(first=(GOOD,)),
                    ['{"relevant": [1, 7, "x", 1]}', "Fine [1] [9]."])
    assert result.used_chunks == ["p1#000"] and result.cited_chunks == ["p1#000"]


def test_parse_json_tolerates_extra_text():
    assert parse_json('Sure! {"query": "abc"} hope that helps') == {"query": "abc"}
    assert parse_json("not json") == {}
    assert parse_json("[1, 2]") == {}


def test_ollama_payload_is_deterministic_and_json_mode_optional():
    client = OllamaClient(model="qwen2.5:3b")
    payload = client.build_payload("sys", "hi", json_mode=True, max_tokens=50)
    assert payload["options"]["temperature"] == 0 and payload["options"]["seed"] == 42
    assert payload["format"] == "json" and payload["stream"] is False
    assert "format" not in client.build_payload("sys", "hi", json_mode=False, max_tokens=50)
    json.dumps(payload)  # must be serialisable
