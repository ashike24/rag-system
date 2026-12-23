"""Minimal client for a local Ollama model that records tokens and time per call."""
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

OLLAMA_URL = "http://localhost:11434/api/chat"
ANSWER_MODEL = "qwen2.5:3b"
JUDGE_MODEL = "llama3.1:8b"


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class OllamaClient:
    def __init__(self, model: str = ANSWER_MODEL, url: str = OLLAMA_URL,
                 num_ctx: int = 4096, timeout: int = 300):
        self.model, self.url, self.num_ctx, self.timeout = model, url, num_ctx, timeout

    def build_payload(self, system: str, user: str, json_mode: bool, max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            # temperature 0 + fixed seed: the same question gives the same answer
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.num_ctx,
                        "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        return payload

    def chat(self, system: str, user: str, json_mode: bool = False,
             max_tokens: int = 400) -> LLMResponse:
        body = json.dumps(self.build_payload(system, user, json_mode, max_tokens)).encode()
        start = time.perf_counter()
        data = self._post_with_retries(body)
        return LLMResponse(text=data["message"]["content"].strip(),
                           prompt_tokens=data.get("prompt_eval_count", 0),
                           completion_tokens=data.get("eval_count", 0),
                           seconds=time.perf_counter() - start)

    def _post_with_retries(self, body: bytes, attempts: int = 3, wait: float = 5.0) -> dict:
        """Retry server errors (5xx), which Ollama returns while a model is still loading."""
        for attempt in range(1, attempts + 1):
            request = urllib.request.Request(self.url, data=body,
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as err:
                detail = err.read().decode(errors="replace")[:300]
                if err.code < 500 or attempt == attempts:
                    raise RuntimeError(f"Ollama returned {err.code}: {detail}") from err
                time.sleep(wait * attempt)


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating extra text around it."""
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                value = json.loads(match.group())
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}
