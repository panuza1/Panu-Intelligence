"""Local OpenAI-compatible chat API and explicitly synthetic testing backend."""
from dataclasses import dataclass
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
import json
import random
import time


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    finish_reason: str
    timings: dict | None = None


class LocalChat:
    kind = "local-llm"

    def __init__(self, base_url: str, model: str, thinking: str, timeout: float):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Use a loopback llama.cpp endpoint; external assessments use import-frontier.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.thinking, self.timeout = model, thinking, timeout

    def ask(self, prompt: str, cap: int, seed: int, temperature: float) -> Reply:
        if self.thinking != "default":
            prompt += " /think" if self.thinking == "think" else " /no_think"
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": cap, "temperature": temperature, "seed": seed, "stream": False}
        req = Request(self.url, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
        start = time.perf_counter()
        with urlopen(req, timeout=self.timeout) as response:
            data = json.load(response)
        choice, usage = data["choices"][0], data["usage"]
        pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
        if type(pt) is not int or type(ct) is not int or min(pt, ct) < 0 or ct > cap:
            raise RuntimeError(f"Invalid usage or server exceeded max_tokens: {usage}")
        content = choice["message"].get("content") or ""
        if not isinstance(content, str):
            raise RuntimeError("Expected text content from chat endpoint")
        return Reply(content, pt, ct, time.perf_counter()-start, choice.get("finish_reason") or "unknown",
                     data.get("timings"))


class FixtureChat:
    """Synthetic transport for smoke tests. Responses and token counts are artificial."""
    kind = "fixture"

    def ask(self, prompt: str, cap: int, seed: int, temperature: float) -> Reply:
        rng = random.Random(seed)
        candidates = ["0", "1", "2", "[0, 1]", "(1+2)"]
        answer = "FINAL: " + rng.choice(candidates)
        if "CONTROLLER_POLICY_JSON" in prompt:
            answer = 'FINAL: {"exploration": 1.0, "repair_bias": 0.5, "agreement": 2, "base_share": 0.8, "strategy": "decompose"}'
        tokens = min(cap, len(answer.split())+2)
        return Reply(answer if cap >= 4 else "", len(prompt.split()), tokens, 0.0, "fixture")
