"""Claude implementation of :class:`src.llm.LLMClient` (Anthropic Python SDK).

* Structured outputs (``output_config.format``) guarantee schema-valid JSON.
* Effort is set explicitly (Claude Opus 5.5 defaults to ``medium``).
* Server-side refusal fallbacks are enabled (``fallbacks="default"``).
* The SDK handles retries with backoff; billing errors are not retried.
* Responses are cached on disk like the OpenAI client (re-runs are free).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from src.config import PROJECT_ROOT
from src.llm import CACHE_DIR, JsonDiskCache, LLMClient

DEFAULT_CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5")


class AnthropicClient(LLMClient):
    """Claude Messages API with structured JSON output, retries and a disk cache."""

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        effort: str = "medium",
        max_tokens: int = 4096,
        max_retries: int = 4,
        timeout: float = 120.0,
        cache_dir: Optional[Path] = CACHE_DIR,
    ) -> None:
        super().__init__()
        import anthropic
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
        self._cache = JsonDiskCache(cache_dir)

    def complete_json(self, system: str, user: str, schema: Optional[dict] = None) -> dict[str, Any]:
        key = ("anthropic", self.model, self.effort, system, user, schema)
        cached = self._cache.get(*key)
        if cached is not None:
            self.usage.add(cached=True)
            return cached

        params: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
        )
        if schema is not None:
            params["output_config"]["format"] = {"type": "json_schema", "schema": schema}
        if self.model in _FALLBACK_MODELS:
            # Re-run on a fallback model if a safety classifier declines (rare for this task).
            response = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        else:
            response = self._client.messages.create(**params)

        self.usage.add(prompt=response.usage.input_tokens, completion=response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request ({getattr(response, 'stop_details', None)})")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Claude hit max_tokens before finishing the JSON answer")
        text = next((b.text for b in response.content if b.type == "text"), "")
        result = json.loads(text)
        self._cache.put(result, *key)
        return result
