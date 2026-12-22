"""LLM access layer: a provider-agnostic interface plus an OpenAI implementation.

* ``LLMClient`` is the only thing rerankers / agents depend on (Dependency
  Inversion), so tests inject a fake and the provider can be swapped.
* ``OpenAIClient`` adds what production calls need: JSON output, retries with
  exponential backoff, a content-addressed disk cache (re-runs are free and
  reproducible) and thread-safe token accounting for cost reporting.

The API key is read from the environment / a local ``.env`` (git-ignored) and is
never logged or written to the cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.config import PROJECT_ROOT

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
CACHE_DIR = PROJECT_ROOT / ".cache" / "llm"


@dataclass
class UsageTracker:
    """Thread-safe counters of calls, cache hits and tokens."""

    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, prompt: int = 0, completion: int = 0, cached: bool = False) -> None:
        with self._lock:
            self.calls += 1
            self.cache_hits += int(cached)
            self.prompt_tokens += prompt
            self.completion_tokens += completion

    def as_dict(self) -> dict[str, int]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


_QUOTA_ERRORS = frozenset({"insufficient_quota", "credit_balance_exhausted"})


def _is_quota_error(exc: Exception) -> bool:
    """True for billing errors (no credits): permanent, so never retried."""
    body = getattr(exc, "body", None)
    kind = body.get("type") if isinstance(body, dict) else None
    return getattr(exc, "code", None) in _QUOTA_ERRORS or kind in _QUOTA_ERRORS


class LLMClient(ABC):
    """Minimal interface: one JSON-returning chat completion."""

    model: str = "unknown"

    def __init__(self) -> None:
        self.usage = UsageTracker()

    @abstractmethod
    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Return the model's reply parsed as a JSON object."""


class OpenAIClient(LLMClient):
    """OpenAI chat completions with JSON mode, retries and a disk cache."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        max_retries: int = 4,
        timeout: float = 60.0,
        cache_dir: Optional[Path] = CACHE_DIR,
    ) -> None:
        super().__init__()
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv(PROJECT_ROOT / ".env")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set (add it to .env, see .env.example).")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._client = OpenAI(timeout=timeout, max_retries=0)  # retries handled below
        self._cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def supports_temperature(self) -> bool:
        """Reasoning models (gpt-5*, o*) only accept the default temperature."""
        return not self.model.startswith(("gpt-5", "o1", "o3", "o4"))

    def _cache_path(self, system: str, user: str) -> Optional[Path]:
        if self._cache_dir is None:
            return None
        key = json.dumps([self.model, self.temperature, system, user], ensure_ascii=False)
        return self._cache_dir / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        path = self._cache_path(system, user)
        if path is not None and path.exists():
            self.usage.add(cached=True)
            return json.loads(path.read_text(encoding="utf-8"))

        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        for attempt in range(self.max_retries + 1):
            try:
                params: dict[str, Any] = dict(
                    model=self.model,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                if self.supports_temperature:
                    params["temperature"] = self.temperature
                response = self._client.chat.completions.create(**params)
                break
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                # An exhausted quota is a 429 too, but retrying it only wastes time.
                if attempt == self.max_retries or _is_quota_error(exc):
                    raise
                time.sleep(min(2**attempt, 20))

        usage = response.usage
        self.usage.add(prompt=usage.prompt_tokens if usage else 0, completion=usage.completion_tokens if usage else 0)
        result = json.loads(response.choices[0].message.content or "{}")
        if path is not None:
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
