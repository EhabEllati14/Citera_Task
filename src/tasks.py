"""Deliverables: ``predict_product_id`` functions, one per method.

Every function has the required signature ``(df) -> list[str]``: it takes a
DataFrame with ``requirement`` and ``requirement_detail`` columns and returns one
product id per row, in the same order.

Production models are fitted lazily on the full catalog plus *all* labeled
requirements (the more history, the better) and cached for the process lifetime.

Note on evaluation: because the production model has seen every row of
``requirements.csv``, scoring it on that same file is optimistic (the history
retriever finds the answer). Honest numbers come from
``experiments/method1_hybrid.py``, which fits on a training split only. To
evaluate any method with ``src.evaluate.evaluate_product_prediction``, fit a
matcher on the train split and pass its ``predict`` method, e.g.::

    matcher = build_method1_matcher(train)
    evaluate_product_prediction(test, matcher.predict)
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Optional

import pandas as pd

from src.config import (
    AGENT_MAX_TURNS,
    AGENT_MODEL,
    CASCADE_THRESHOLD,
    RERANK_FEW_SHOT,
    RERANK_MODEL,
    RERANK_TOP_K,
)
from src.load_data import load_products, load_requirements
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher


def build_method1_matcher(labeled: Optional[pd.DataFrame] = None) -> LearnedFusionMatcher:
    """Method 1 (hybrid retrieval + learned fusion) fitted on the catalog and ``labeled`` history."""
    return LearnedFusionMatcher().fit(load_products(), labeled)


@lru_cache(maxsize=1)
def _production_method1() -> LearnedFusionMatcher:
    return build_method1_matcher(load_requirements())


def predict_product_id_hybrid(df: pd.DataFrame) -> Iterable[str]:
    """Method 1: hybrid retrieval (BM25 + char TF-IDF + history kNN + codes + dimensions + prior)
    with a learned (gradient-boosted) fusion of the signals. No LLM, ~ms per requirement."""
    return _production_method1().predict(df)


def build_method2_matcher(labeled: Optional[pd.DataFrame] = None) -> LLMRerankMatcher:
    """Method 2 (method 1 candidates + LLM listwise reranker); needs ANTHROPIC_API_KEY in .env."""
    from src.llm import make_llm_client  # imported lazily: method 1 must work without the SDK/key

    return LLMRerankMatcher(
        make_llm_client("anthropic", RERANK_MODEL), top_k=RERANK_TOP_K, n_examples=RERANK_FEW_SHOT
    ).fit(load_products(), labeled)


@lru_cache(maxsize=1)
def _production_method2() -> LLMRerankMatcher:
    from src.llm import make_llm_client

    # Reuse the fitted method 1 model as stage 1 instead of fitting a second copy.
    return LLMRerankMatcher(
        make_llm_client("anthropic", RERANK_MODEL),
        retriever=_production_method1(),
        top_k=RERANK_TOP_K,
        n_examples=RERANK_FEW_SHOT,
    ).fit(
        load_products(), refit_retriever=False
    )


def predict_product_id_llm_rerank(df: pd.DataFrame) -> Iterable[str]:
    """Method 2: method 1 proposes the top-20 candidates; an LLM reads the requirement, the
    candidates and similar past requirements (few-shot) and picks one. Falls back to the
    method 1 top-1 on any API or parsing failure."""
    return _production_method2().predict(df)


@lru_cache(maxsize=1)
def _production_method3():
    from src.agent import AgentMatcher, CascadeMatcher, ClaudeAgentBackend

    # Shares the fitted method 1 retriever and the method 2 reranker (and its cache).
    reranker = _production_method2()
    agent = AgentMatcher(
        ClaudeAgentBackend(model=AGENT_MODEL), retriever=reranker.retriever, max_turns=AGENT_MAX_TURNS
    ).fit(load_products(), refit_retriever=False)
    return CascadeMatcher(reranker, agent, threshold=CASCADE_THRESHOLD)


def predict_product_id_agentic(df: pd.DataFrame) -> Iterable[str]:
    """Method 3: method 2 answers; requirements with confidence < 0.8 are escalated to a
    tool-using agent (catalog search, keyword filter, product lookup) that may pick
    products outside the retrieved shortlist. Capped at 6 turns, falls back safely."""
    return _production_method3().predict(df)


def predict_product_id(df: pd.DataFrame) -> Iterable[str]:
    """Default deliverable: method 2 — the best accuracy per dollar on the hold-out
    (0.575 acc@1 vs 0.520 for method 1 and 0.570 for method 3, at $0.11 / 200 requests).
    Without an API key or network it degrades to method 1 answers (per-call fallback)."""
    return predict_product_id_llm_rerank(df)
