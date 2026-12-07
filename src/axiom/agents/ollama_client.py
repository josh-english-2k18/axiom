"""Lightweight local Ollama client with dual-cost token & latency accounting for Study 3."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from axiom.core.models import InferenceCost

DEFAULT_OLLAMA_URL = os.environ.get("AXIOM_OLLAMA_URL", "http://127.0.0.1:11434")
# Reference shadow frontier API pricing ($/1M tokens) for economic metareasoning accounting
SHADOW_INPUT_USD_PER_M = 1.50
SHADOW_OUTPUT_USD_PER_M = 6.00


@dataclass(frozen=True)
class LLMResponse:
    content: str
    parsed_json: dict[str, Any] | None
    inference_cost: InferenceCost
    model: str


def chat_json(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    think: bool = False,
    temperature: float = 0.1,
    timeout_seconds: int = 120,
) -> LLMResponse:
    """Call Ollama /api/chat requesting JSON output and record exact tokens, latency, and shadow USD."""
    options: dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": 8192,
        "num_predict": 200,
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "think": think,
        "options": options,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0

    msg = raw.get("message", {})
    content = str(msg.get("content", "")).strip()
    prompt_toks = int(raw.get("prompt_eval_count", 0))
    comp_toks = int(raw.get("eval_count", 0))
    # Approximate reasoning tokens if thinking text was returned separately
    thinking_text = str(msg.get("thinking", ""))
    reasoning_toks = max(0, len(thinking_text) // 4) if thinking_text else 0

    shadow_api_usd = (
        (prompt_toks / 1_000_000.0) * SHADOW_INPUT_USD_PER_M
        + (comp_toks / 1_000_000.0) * SHADOW_OUTPUT_USD_PER_M
    )
    inf_cost = InferenceCost(
        planner_cpu_seconds=wall,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        reasoning_tokens=reasoning_toks,
        api_latency_seconds=wall,
        api_usd=shadow_api_usd,
    )

    parsed: dict[str, Any] | None = None
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # Attempt to salvage JSON object if wrapped in stray text
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(content[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    return LLMResponse(
        content=content,
        parsed_json=parsed,
        inference_cost=inf_cost,
        model=model,
    )


def unload_model(model: str, base_url: str = DEFAULT_OLLAMA_URL) -> None:
    """Politely unload an Ollama model from VRAM after Study 3 finishes."""
    payload = {"model": model, "keep_alive": 0}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except OSError:
        pass
