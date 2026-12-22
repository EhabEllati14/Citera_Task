"""Method 2: hybrid retrieval + LLM listwise reranker.

Retrieval (method 1) is good at finding the right product *family*; the
remaining errors are decisions that need reading comprehension: the right size
or series, "ohne Absenkautomatik", or which of several cited products is the
main one. The LLM sees the requirement, the top-k candidates and the most
similar past requirements with their chosen products (few-shot), and picks one.

Design choices:
* Listwise (all candidates in one prompt): one call per requirement and the
  model can compare near-identical variants side by side.
* Candidates are referenced by a short index, not by id, so the model cannot
  invent product ids; any invalid answer falls back to the retrieval top-1.
* Calls run concurrently; failures never break a batch (graceful fallback).
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.llm import LLMClient
from src.matchers import Candidate, LearnedFusionMatcher, ProductMatcher, validate_requirements
from src.retrieval import HistoryRetriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a product specialist for Duravit sanitary products (toilets, washbasins, \
bathtubs, WC seats, accessories). A construction tender requirement (German) must be matched to \
exactly ONE product from a candidate list taken from the manufacturer's catalog.

How to decide:
1. Identify the MAIN product requested (the headline says what is ordered; order numbers of \
accessories or matching items may also appear in the text - do not pick those unless they are the \
main item).
2. Match product type, series (e.g. Starck 3, D-Code, ME by Starck, DuraStyle, Vero), dimensions \
(width x depth in mm), and options: rimless, with/without overflow (ÜL), tap holes (HL), \
soft-close (Absenkautomatik / SoftClose), Vital/barrier-free, colour/finish (WonderGliss, HYG).
3. An explicitly cited order number of the main product is strong evidence.
4. Past requirements with their chosen products show how this customer base usually decides.

Answer with JSON only: {"choice": <candidate index>, "confidence": <0..1>, "reason": "<max 20 words>"}"""

_MAX_DETAIL_CHARS = 1500

# Enforced by providers with structured outputs (Claude); a hint for JSON-mode providers.
RERANK_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["choice", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class RerankDecision:
    """Outcome of one rerank call (kept for analysis and explainability)."""

    product_id: str
    confidence: float
    reason: str
    fallback: bool


class LLMRerankMatcher(ProductMatcher):
    """Two-stage matcher: ``retriever`` proposes ``top_k`` candidates, the LLM picks one."""

    def __init__(
        self,
        llm: LLMClient,
        retriever: Optional[LearnedFusionMatcher] = None,
        top_k: int = 20,
        n_examples: int = 3,
        max_workers: int = 8,
    ) -> None:
        self.llm = llm
        self.retriever = retriever or LearnedFusionMatcher()
        self.top_k = top_k
        self.n_examples = n_examples
        self.max_workers = max_workers
        self._products: Optional[pd.DataFrame] = None
        self.last_decisions: list[RerankDecision] = []

    def fit(
        self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None, refit_retriever: bool = True
    ) -> "LLMRerankMatcher":
        """Index the catalog; pass ``refit_retriever=False`` to reuse an already fitted retriever."""
        self._products = products.set_index("product_id")
        if refit_retriever:
            self.retriever.fit(products, labeled)
        return self

    # ---- prompt construction --------------------------------------------------
    def _history(self) -> Optional[HistoryRetriever]:
        for r in self.retriever.base.retrievers:
            if isinstance(r, HistoryRetriever):
                return r
        return None

    def _describe(self, product_id: str) -> str:
        row = self._products.loc[product_id]
        return f"{row['name']} | {row['description']}"

    def build_prompt(self, requirement: pd.Series, candidates: list[Candidate], examples: pd.DataFrame) -> str:
        headline = str(requirement.get("requirement") or "").strip()
        detail = str(requirement.get("requirement_detail") or "").strip()[:_MAX_DETAIL_CHARS]
        parts = []
        if self.n_examples and not examples.empty:
            parts.append("Similar past requirements and the product chosen for them:")
            for _, ex in examples.iterrows():
                parts.append(f"- \"{str(ex['requirement']).strip()[:150]}\" -> {self._products.loc[ex['product_id'], 'name']}")
            parts.append("")
        parts.append(f"REQUIREMENT HEADLINE: {headline}")
        parts.append(f"REQUIREMENT DETAIL: {detail}")
        parts.append("")
        parts.append("CANDIDATES:")
        for i, cand in enumerate(candidates):
            parts.append(f"[{i}] id={cand.product_id} | {self._describe(cand.product_id)}")
        return "\n".join(parts)

    # ---- inference ------------------------------------------------------------
    def _decide(self, requirement: pd.Series, candidates: list[Candidate], examples: pd.DataFrame) -> RerankDecision:
        fallback = RerankDecision(candidates[0].product_id, 0.0, "fallback: retrieval top-1", True)
        try:
            answer = self.llm.complete_json(
                SYSTEM_PROMPT, self.build_prompt(requirement, candidates, examples), schema=RERANK_SCHEMA
            )
            choice = int(answer["choice"])
            if not 0 <= choice < len(candidates):
                return fallback
            return RerankDecision(
                candidates[choice].product_id,
                float(answer.get("confidence", 0.0)),
                str(answer.get("reason", ""))[:200],
                False,
            )
        except Exception as exc:  # network, parsing, schema: never fail the batch
            logger.warning("LLM rerank failed, using retrieval top-1: %s", exc)
            return fallback

    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        validate_requirements(df)
        if df.empty:
            return []
        df = df.reset_index(drop=True)
        candidate_lists = self.retriever.rank(df, k=max(k, self.top_k))
        history = self._history()
        examples = (
            history.nearest_examples(df, self.n_examples)
            if history is not None and self.n_examples
            else [pd.DataFrame()] * len(df)
        )
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            decisions = list(
                pool.map(
                    lambda q: self._decide(df.iloc[q], candidate_lists[q][: self.top_k], examples[q]),
                    range(len(df)),
                )
            )
        self.last_decisions = decisions
        ranked = []
        for decision, cands in zip(decisions, candidate_lists):
            chosen = next(c for c in cands if c.product_id == decision.product_id)
            rest = [c for c in cands if c.product_id != decision.product_id]
            ranked.append(([Candidate(chosen.product_id, 1.0 + decision.confidence)] + rest)[:k])
        return ranked
