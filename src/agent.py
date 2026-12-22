"""Method 3: agentic retrieval — an LLM that searches the catalog with tools.

Methods 1-2 can only choose among the top-20 retrieved candidates; for 16 % of
test requirements the right product is not among them. The agent is not bound
to a fixed list: it sees the requirement plus the stage-1 shortlist, and can

* ``search_catalog(query)``   — run the hybrid retriever with its own reformulated query,
* ``filter_catalog(keywords)`` — exact keyword filter (series, type, mm sizes, options),
* ``get_product(product_id)``  — full catalog entry,
* ``submit_answer(...)``       — the final decision (validated against the catalog).

Production pattern — :class:`CascadeMatcher` (Chain of Responsibility): the cheap
method 2 answers when it is confident; only low-confidence requirements are
escalated to the agent. That spends agent tokens exactly where errors are.

The tool loop is written by hand (not the SDK tool runner) to keep explicit
control: a turn cap, answer validation, cost accounting and safe fallbacks.
The LLM backend is injected (``AgentBackend``), so tests use a scripted fake.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from src.config import PROJECT_ROOT
from src.llm import CACHE_DIR, JsonDiskCache, UsageTracker
from src.matchers import Candidate, LearnedFusionMatcher, ProductMatcher, validate_requirements
from src.preprocessing import expand_abbreviations, normalize_text
from src.rerankers import LLMRerankMatcher, RerankDecision

logger = logging.getLogger(__name__)

AGENT_SYSTEM_PROMPT = """You are a product specialist for Duravit sanitary products. Match a \
construction tender requirement (German) to exactly ONE catalog product.

You receive the requirement and a shortlist from a retrieval system. The shortlist is often right \
but not always: the correct product may be missing (other size, series or variant).

Work like this:
1. Determine the MAIN product requested (headline first; cited order numbers of accessories or \
matching items are not the answer unless they are the main item), its type, series, dimensions \
(mm) and options (rimless, overflow ÜL, tap holes HL, soft-close/Absenkautomatik, Vital, colour).
2. If a shortlist item clearly fits, submit it.
3. Otherwise search: search_catalog with a focused German query (type + series + size), or \
filter_catalog with exact keywords (e.g. ["vero", "1200"]). Check details with get_product.
4. Call submit_answer exactly once with a product_id that exists in the catalog. Use at most \
4 tool calls before answering."""

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_catalog",
        "description": "Ranked hybrid search over the product catalog. Returns up to 10 products "
        "(id | name). Use a focused German query: product type, series, dimensions, options.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "filter_catalog",
        "description": "Products whose name or description contains ALL keywords (case-insensitive, "
        'umlauts folded). Returns up to 15 products (id | name). Example: ["d-code", "wand-wc"].',
        "input_schema": {
            "type": "object",
            "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
            "required": ["keywords"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_product",
        "description": "Full catalog entry (name, description, category) for one product_id.",
        "input_schema": {
            "type": "object",
            "properties": {"product_id": {"type": "string"}},
            "required": ["product_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "submit_answer",
        "description": "Submit the final product. Call exactly once, as the last action.",
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string"},
                "confidence": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["product_id", "confidence", "reason"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

_SEARCH_K, _FILTER_K, _SHORTLIST_K = 10, 15, 10
_MAX_DETAIL_CHARS = 1500


class AgentBackend(Protocol):
    """One tool-enabled chat turn; returns an object with ``content``, ``stop_reason``, ``usage``."""

    model: str

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> Any: ...


class ClaudeAgentBackend:
    """Claude Messages API backend for the agent loop."""

    def __init__(self, model: str = "claude-haiku-5-5", effort: str = "medium", max_tokens: int = 4096) -> None:
        import anthropic
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self._client = anthropic.Anthropic(max_retries=4, timeout=120.0)

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> Any:
        return self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            output_config={"effort": self.effort},
        )


class CatalogTools:
    """Deterministic tool implementations over the catalog (no LLM inside)."""

    def __init__(self, products: pd.DataFrame, retriever: LearnedFusionMatcher) -> None:
        self.products = products.set_index("product_id")
        self._retriever = retriever
        self._search_text = (
            (products["name"] + " " + products["description"]).map(normalize_text).map(expand_abbreviations)
        ).set_axis(products["product_id"])

    def _lines(self, ids: list[str]) -> str:
        if not ids:
            return "No products found."
        return "\n".join(f"{pid} | {self.products.at[pid, 'name']}" for pid in ids)

    def search_catalog(self, query: str) -> str:
        frame = pd.DataFrame({"requirement": [query], "requirement_detail": [""]})
        return self._lines([c.product_id for c in self._retriever.base.rank(frame, k=_SEARCH_K)[0]])

    def filter_catalog(self, keywords: list[str]) -> str:
        terms = [expand_abbreviations(normalize_text(k)) for k in keywords if normalize_text(k)]
        if not terms:
            return "Provide at least one keyword."
        mask = pd.Series(True, index=self._search_text.index)
        for term in terms:
            mask &= self._search_text.str.contains(term, regex=False)
        return self._lines(list(self._search_text.index[mask][:_FILTER_K]))

    def get_product(self, product_id: str) -> str:
        if product_id not in self.products.index:
            return f"Unknown product_id {product_id!r}."
        row = self.products.loc[product_id]
        return f"{product_id} | {row['name']} | {row['description']} | category: {row['category']}"

    def execute(self, name: str, args: dict[str, Any]) -> str:
        if name == "search_catalog":
            return self.search_catalog(str(args.get("query", "")))
        if name == "filter_catalog":
            return self.filter_catalog(list(args.get("keywords") or []))
        if name == "get_product":
            return self.get_product(str(args.get("product_id", "")))
        return f"Unknown tool {name!r}."


@dataclass(frozen=True)
class AgentTrace:
    """Outcome of one agent run (for analysis and explainability)."""

    decision: RerankDecision
    tool_calls: list[str]
    turns: int


class AgentMatcher(ProductMatcher):
    """Method 3 (standalone): tool-using agent seeded with the method 1 shortlist."""

    def __init__(
        self,
        backend: AgentBackend,
        retriever: LearnedFusionMatcher | None = None,
        max_turns: int = 6,
        max_workers: int = 6,
        cache_dir: Path | None = CACHE_DIR,
    ) -> None:
        self.backend = backend
        self.retriever = retriever or LearnedFusionMatcher()
        self.max_turns = max_turns
        self.max_workers = max_workers
        self.usage = UsageTracker()
        self._cache = JsonDiskCache(cache_dir)
        self._tools: CatalogTools | None = None
        self.last_traces: list[AgentTrace] = []

    def fit(
        self, products: pd.DataFrame, labeled: pd.DataFrame | None = None, refit_retriever: bool = True
    ) -> AgentMatcher:
        if refit_retriever:
            self.retriever.fit(products, labeled)
        self._tools = CatalogTools(products, self.retriever)
        return self

    def _initial_message(self, requirement: pd.Series, shortlist: list[Candidate], hint: str | None) -> str:
        headline = str(requirement.get("requirement") or "").strip()
        detail = str(requirement.get("requirement_detail") or "").strip()[:_MAX_DETAIL_CHARS]
        lines = [f"REQUIREMENT HEADLINE: {headline}", f"REQUIREMENT DETAIL: {detail}", "", "SHORTLIST (retrieval):"]
        lines += [f"- {self._tools.get_product(c.product_id)}" for c in shortlist]
        if hint:
            lines += ["", f"NOTE: {hint}"]
        return "\n".join(lines)

    def run_one(self, requirement: pd.Series, shortlist: list[Candidate], hint: str | None = None) -> AgentTrace:
        """Run the tool loop for one requirement; never raises (falls back to the shortlist top-1)."""
        fallback = RerankDecision(shortlist[0].product_id, 0.0, "fallback: retrieval top-1", True)
        first = self._initial_message(requirement, shortlist, hint)
        key = ("agent", self.backend.model, AGENT_SYSTEM_PROMPT, first, self.max_turns)
        cached = self._cache.get(*key)
        if cached is not None:
            self.usage.add(cached=True)
            return AgentTrace(RerankDecision(**cached["decision"]), cached["tool_calls"], cached["turns"])

        messages: list[dict] = [{"role": "user", "content": first}]
        tool_calls: list[str] = []
        decision: RerankDecision | None = None
        turns = 0
        try:
            for turns in range(1, self.max_turns + 1):
                response = self.backend.create(AGENT_SYSTEM_PROMPT, messages, _TOOLS)
                self.usage.add(prompt=response.usage.input_tokens, completion=response.usage.output_tokens)
                uses = [b for b in response.content if b.type == "tool_use"]
                if not uses:
                    break  # model answered in text without submitting: fall back
                messages.append({"role": "assistant", "content": response.content})
                results = []
                for use in uses:
                    tool_calls.append(f"{use.name}({json.dumps(use.input, ensure_ascii=False)[:120]})")
                    if use.name == "submit_answer":
                        pid = str(use.input.get("product_id", "")).strip()
                        if pid in self._tools.products.index:
                            decision = RerankDecision(
                                pid,
                                float(use.input.get("confidence", 0.0)),
                                str(use.input.get("reason", ""))[:200],
                                False,
                            )
                            break
                        output = f"Unknown product_id {pid!r}: submit an id from the catalog."
                    else:
                        output = self._tools.execute(use.name, use.input)
                    results.append({"type": "tool_result", "tool_use_id": use.id, "content": output})
                if decision is not None:
                    break
                if turns == self.max_turns - 1:
                    results.append({"type": "text", "text": "Last turn: call submit_answer now."})
                messages.append({"role": "user", "content": results})
        except Exception as exc:  # API/network failure: never break the batch
            logger.warning("Agent failed, using retrieval top-1: %s", exc)
            return AgentTrace(fallback, tool_calls, turns)

        trace = AgentTrace(decision or fallback, tool_calls, turns)
        if decision is not None:
            self._cache.put({"decision": decision.__dict__, "tool_calls": tool_calls, "turns": turns}, *key)
        return trace

    def run_many(self, df: pd.DataFrame, hints: list[str | None] | None = None) -> list[AgentTrace]:
        shortlists = self.retriever.rank(df, k=_SHORTLIST_K)
        hints = hints or [None] * len(df)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(lambda q: self.run_one(df.iloc[q], shortlists[q], hints[q]), range(len(df))))

    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        validate_requirements(df)
        if df.empty:
            return []
        df = df.reset_index(drop=True)
        self.last_traces = self.run_many(df)
        base = self.retriever.rank(df, k=k)
        return [_put_first(t.decision, cands, k) for t, cands in zip(self.last_traces, base)]


class CascadeMatcher(ProductMatcher):
    """Method 3 (production): method 2 answers; low-confidence cases escalate to the agent."""

    def __init__(self, reranker: LLMRerankMatcher, agent: AgentMatcher, threshold: float = 0.8) -> None:
        self.reranker = reranker
        self.agent = agent
        self.threshold = threshold
        self.last_escalated: list[bool] = []
        self.last_decisions: list[RerankDecision] = []

    def fit(self, products: pd.DataFrame, labeled: pd.DataFrame | None = None) -> CascadeMatcher:
        self.reranker.fit(products, labeled)  # fits the shared retriever once
        self.agent.retriever = self.reranker.retriever
        self.agent.fit(products, refit_retriever=False)
        return self

    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        validate_requirements(df)
        if df.empty:
            return []
        df = df.reset_index(drop=True)
        ranked = self.reranker.rank(df, k=k)
        first = self.reranker.last_decisions
        escalate = [d.fallback or d.confidence < self.threshold for d in first]
        idx = [i for i, e in enumerate(escalate) if e]
        decisions = list(first)
        if idx:
            hints = [
                f"A first-pass reranker picked {first[i].product_id} with low confidence "
                f"({first[i].confidence:.2f}): verify it or find a better match."
                for i in idx
            ]
            traces = self.agent.run_many(df.iloc[idx].reset_index(drop=True), hints)
            for i, trace in zip(idx, traces):
                decisions[i] = trace.decision
                ranked[i] = _put_first(trace.decision, ranked[i], k)
        self.last_escalated, self.last_decisions = escalate, decisions
        return ranked


def _put_first(decision: RerankDecision, cands: list[Candidate], k: int) -> list[Candidate]:
    """Place the decided product first (it may come from outside the candidate list)."""
    rest = [c for c in cands if c.product_id != decision.product_id]
    return ([Candidate(decision.product_id, 1.0 + decision.confidence)] + rest)[:k]
