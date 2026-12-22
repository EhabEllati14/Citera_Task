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

import logging
from collections.abc import Iterable
from functools import lru_cache

import pandas as pd

from src.config import (
    AGENT_MAX_TURNS,
    AGENT_MODEL,
    CASCADE_THRESHOLD,
    RERANK_FEW_SHOT,
    RERANK_MODEL,
    RERANK_MODEL_OPENAI,
    RERANK_TOP_K,
)
from src.load_data import load_products, load_requirements
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher

logger = logging.getLogger(__name__)


def build_method1_matcher(labeled: pd.DataFrame | None = None) -> LearnedFusionMatcher:
    """Method 1 (hybrid retrieval + learned fusion) fitted on the catalog and ``labeled`` history."""
    return LearnedFusionMatcher().fit(load_products(), labeled)


@lru_cache(maxsize=1)
def _production_method1() -> LearnedFusionMatcher:
    return build_method1_matcher(load_requirements())


def predict_product_id_hybrid(df: pd.DataFrame) -> Iterable[str]:
    """Method 1: hybrid retrieval (BM25 + char TF-IDF + history kNN + codes + dimensions + prior)
    with a learned (gradient-boosted) fusion of the signals. No LLM, ~ms per requirement."""
    return _production_method1().predict(df)


def _reranker_client():
    """LLM client for method 2 from whichever key is configured, or ``None`` if there is none."""
    from src.llm import configured_provider, make_llm_client  # lazy: method 1 needs no SDK/key

    provider = configured_provider()
    if provider is None:
        return None
    model = RERANK_MODEL_OPENAI if provider == "openai" else RERANK_MODEL
    return make_llm_client(provider, model)


def build_method2_matcher(labeled: pd.DataFrame | None = None) -> LLMRerankMatcher:
    """Method 2 (method 1 candidates + LLM listwise reranker); needs an LLM API key."""
    client = _reranker_client()
    if client is None:
        raise RuntimeError("Method 2 needs ANTHROPIC_API_KEY or OPENAI_API_KEY (see .env.example).")
    return LLMRerankMatcher(client, top_k=RERANK_TOP_K, n_examples=RERANK_FEW_SHOT).fit(load_products(), labeled)


@lru_cache(maxsize=1)
def _production_method2() -> LLMRerankMatcher | None:
    """Method 2 on the shared method 1 model; ``None`` when no LLM key is configured."""
    client = _reranker_client()
    if client is None:
        logger.warning("No LLM API key configured: serving method 1 (hybrid retrieval) answers.")
        return None
    # Reuse the fitted method 1 model as stage 1 instead of fitting a second copy.
    return LLMRerankMatcher(
        client, retriever=_production_method1(), top_k=RERANK_TOP_K, n_examples=RERANK_FEW_SHOT
    ).fit(load_products(), refit_retriever=False)


def predict_product_id_llm_rerank(df: pd.DataFrame) -> Iterable[str]:
    """Method 2: method 1 proposes the top-20 candidates; an LLM reads the requirement, the
    candidates and similar past requirements (few-shot) and picks one. Falls back to the
    method 1 top-1 on any API or parsing failure."""
    matcher = _production_method2()
    return matcher.predict(df) if matcher is not None else predict_product_id_hybrid(df)


@lru_cache(maxsize=1)
def _production_method3():
    """Cascade on the shared models; ``None`` unless Claude is configured (the agent uses Claude tools)."""
    from src.agent import AgentMatcher, CascadeMatcher, ClaudeAgentBackend
    from src.llm import configured_provider

    reranker = _production_method2()
    if reranker is None or configured_provider() != "anthropic":
        logger.warning("Method 3 needs ANTHROPIC_API_KEY: serving method 2 / method 1 answers.")
        return None
    # Shares the fitted method 1 retriever and the method 2 reranker (and its cache).
    agent = AgentMatcher(
        ClaudeAgentBackend(model=AGENT_MODEL), retriever=reranker.retriever, max_turns=AGENT_MAX_TURNS
    ).fit(load_products(), refit_retriever=False)
    return CascadeMatcher(reranker, agent, threshold=CASCADE_THRESHOLD)


def predict_product_id_agentic(df: pd.DataFrame) -> Iterable[str]:
    """Method 3: method 2 answers; requirements with confidence < 0.8 are escalated to a
    tool-using agent (catalog search, keyword filter, product lookup) that may pick
    products outside the retrieved shortlist. Capped at 6 turns, falls back safely."""
    cascade = _production_method3()
    return cascade.predict(df) if cascade is not None else predict_product_id_llm_rerank(df)


def predict_product_id(df: pd.DataFrame) -> Iterable[str]:
    """Default deliverable: method 2 — the best accuracy per dollar on the hold-out
    (0.575 acc@1 vs 0.520 for method 1 and 0.570 for method 3, at $0.11 / 200 requests).
    Uses Claude if ANTHROPIC_API_KEY is set, else OpenAI if OPENAI_API_KEY is set, else serves
    method 1 answers directly; any failed LLM call also falls back to the method 1 answer."""
    return predict_product_id_llm_rerank(df)
