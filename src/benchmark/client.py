"""One streaming chat request, measured from the client side with server token counts."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlparse

import httpx


class BenchmarkClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8099", timeout: float = 600.0):
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"base_url scheme must be http or https, got {parsed.scheme!r}")
        if parsed.hostname not in ("127.0.0.1", "localhost") or parsed.username:
            raise ValueError(f"base_url must be a local address, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout, trust_env=False)

    def generate(self, prompt: str, max_tokens: int = 512, seed: int = 1) -> dict[str, Any]:
        """Send one prompt with greedy sampling and prompt caching off.

        Token counts and speeds come from the server. A value the server did not
        report is None; nothing is estimated from the text.
        """
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "cache_prompt": False,
        }
        start = time.perf_counter()
        first: float | None = None
        content: list[str] = []
        reasoning: list[str] = []
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        finish: str | None = None

        url = f"{self.base_url}/v1/chat/completions"
        with self.client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError(f"server error: {chunk['error']}")
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    thought, text = delta.get("reasoning_content"), delta.get("content")
                    if (thought or text) and first is None:
                        first = time.perf_counter()
                    reasoning.append(thought or "")
                    content.append(text or "")
        end = time.perf_counter()

        return {
            "output_text": "".join(content),
            "reasoning_text": "".join(reasoning),
            "ttft_ms": None if first is None else (first - start) * 1000,
            "total_ms": (end - start) * 1000,
            "output_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "tps": timings.get("predicted_per_second"),
            "prompt_tps": timings.get("prompt_per_second"),
            "draft_tokens": timings.get("draft_n"),
            "draft_accepted": timings.get("draft_n_accepted"),
            "finish_reason": finish,
        }

    def close(self) -> None:
        self.client.close()
