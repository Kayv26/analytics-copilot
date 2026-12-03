"""LLM providers behind one tiny interface.

- OllamaProvider: free, local, open-weight model (default: qwen2.5-coder:7b) via the Ollama HTTP API.
- ClaudeProvider: Claude Opus 5.5 through the official Anthropic SDK; used only when ANTHROPIC_API_KEY is set.
- ScriptedProvider: deterministic canned replies, for unit tests.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests


@dataclass
class LLMReply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    model: str = ""


class Provider:
    name = "base"

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1024) -> LLMReply:
        raise NotImplementedError


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = "qwen2.5-coder:7b", host: str = "http://localhost:11434", timeout_s: float = 300):
        self.model, self.host, self.timeout_s = model, host.rstrip("/"), timeout_s

    def complete(self, system, messages, max_tokens=1024):
        start = time.perf_counter()
        r = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, *messages],
                "stream": False,
                # temperature 0 + fixed seed so benchmark runs are reproducible
                "options": {"temperature": 0, "seed": 7, "num_predict": max_tokens, "num_ctx": 8192},
            },
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        data = r.json()
        return LLMReply(
            text=data["message"]["content"],
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=time.perf_counter() - start,
            model=self.model,
        )


class ClaudeProvider(Provider):
    """Claude via the official Anthropic SDK. Thinking stays adaptive (always on for Opus 5.5);
    effort is set explicitly. Server-side refusal fallback is enabled so a declined request is
    retried on the fallback model inside the same call."""

    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY to use the Claude provider.")
        import anthropic  # imported lazily so the local-only setup doesn't need the package

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def complete(self, system, messages, max_tokens=16000):
        start = time.perf_counter()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model refused: {getattr(resp.stop_details, 'category', None)}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMReply(text, resp.usage.input_tokens, resp.usage.output_tokens,
                        time.perf_counter() - start, resp.model)


@dataclass
class ScriptedProvider(Provider):
    """Returns queued replies in order (for tests); records every prompt it was sent."""

    replies: list[str]
    name: str = "scripted"
    calls: list[dict] = field(default_factory=list)

    def complete(self, system, messages, max_tokens=1024):
        self.calls.append({"system": system, "messages": messages})
        return LLMReply(self.replies.pop(0), model="scripted")


def make_provider(name: str | None = None, **kw) -> Provider:
    name = (name or os.environ.get("COPILOT_PROVIDER") or "ollama").lower()
    if name == "claude":
        return ClaudeProvider(**kw)
    if name == "ollama":
        return OllamaProvider(**kw)
    raise ValueError(f"unknown provider {name!r}")
