"""Unit tests for the agent (method 3) and the cascade, with a scripted fake backend."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pandas as pd

from src.agent import AgentMatcher, CascadeMatcher, CatalogTools
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher
from tests.test_method1 import HISTORY, PRODUCTS
from tests.test_method2 import FakeLLM, pick_product

QUERY = pd.DataFrame({"requirement": ["WC-Sitz weiss"], "requirement_detail": ["D-Code ohne Absenkautomatik"]})


def tool_use(name: str, args: dict, uid: str = "t1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=args, id=uid)


def reply(*blocks: Any) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        stop_reason="tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn",
        usage=SimpleNamespace(input_tokens=100, output_tokens=10),
    )


class ScriptedBackend:
    """Returns ``script(turn, messages)``; records every request."""

    model = "fake-agent"

    def __init__(self, script: Callable[[int, list], SimpleNamespace]) -> None:
        self.script = script
        self.calls: list[list] = []

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> SimpleNamespace:
        self.calls.append(list(messages))
        return self.script(len(self.calls), messages)


def make_agent(script, **kwargs) -> tuple[AgentMatcher, ScriptedBackend]:
    backend = ScriptedBackend(script)
    retriever = LearnedFusionMatcher(n_candidates=5, n_folds=3)
    agent = AgentMatcher(backend, retriever=retriever, max_workers=1, cache_dir=None, **kwargs)
    return agent.fit(PRODUCTS, HISTORY), backend


class CatalogToolsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = CatalogTools(PRODUCTS, LearnedFusionMatcher(n_candidates=5, n_folds=3).fit(PRODUCTS, HISTORY))

    def test_filter_requires_all_keywords_and_folds_umlauts(self) -> None:
        out = self.tools.filter_catalog(["Waschtisch", "Überlauf"])
        self.assertIn("0454500000", out)
        self.assertNotIn("2527090000", out)
        self.assertEqual(self.tools.filter_catalog([]), "Provide at least one keyword.")

    def test_search_get_and_unknown(self) -> None:
        self.assertIn("2527090000", self.tools.search_catalog("Wand-WC Starck 3 rimless"))
        self.assertIn("D-Code", self.tools.get_product("0067310000"))
        self.assertIn("Unknown product_id", self.tools.get_product("nope"))
        self.assertIn("Unknown tool", self.tools.execute("rm_rf", {}))


class AgentLoopTest(unittest.TestCase):
    def test_uses_tools_then_submits(self) -> None:
        def script(turn, messages):
            if turn == 1:
                return reply(tool_use("filter_catalog", {"keywords": ["d-code"]}))
            return reply(
                tool_use("submit_answer", {"product_id": "0067310000", "confidence": 0.9, "reason": "ok"}, "t2")
            )

        agent, backend = make_agent(script)
        self.assertEqual(agent.predict(QUERY), ["0067310000"])
        trace = agent.last_traces[0]
        self.assertEqual(trace.turns, 2)
        self.assertFalse(trace.decision.fallback)
        tool_result = backend.calls[1][-1]["content"][0]  # the filter result was sent back
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertIn("0067310000", tool_result["content"])

    def test_rejects_unknown_id_and_lets_model_retry(self) -> None:
        def script(turn, messages):
            pid = "HALLUCINATED" if turn == 1 else "0454500000"
            return reply(tool_use("submit_answer", {"product_id": pid, "confidence": 0.5, "reason": "r"}, f"t{turn}"))

        agent, backend = make_agent(script)
        self.assertEqual(agent.predict(QUERY), ["0454500000"])
        self.assertIn("Unknown product_id", backend.calls[1][-1]["content"][0]["content"])

    def test_respects_max_turns_and_falls_back(self) -> None:
        agent, backend = make_agent(
            lambda t, m: reply(tool_use("search_catalog", {"query": "x"}, f"t{t}")), max_turns=3
        )
        baseline = LearnedFusionMatcher(n_candidates=5, n_folds=3).fit(PRODUCTS, HISTORY).predict(QUERY)
        self.assertEqual(agent.predict(QUERY), baseline)
        self.assertEqual(len(backend.calls), 3)  # hard iteration cap
        self.assertTrue(agent.last_traces[0].decision.fallback)
        last_user = backend.calls[2][-1]["content"]
        self.assertTrue(any(b.get("type") == "text" and "submit_answer" in b["text"] for b in last_user))

    def test_api_error_and_text_only_answers_fall_back(self) -> None:
        def boom(turn, messages):
            raise RuntimeError("API down")

        for script in (boom, lambda t, m: reply(SimpleNamespace(type="text", text="I think it's the seat"))):
            agent, _ = make_agent(script)
            self.assertEqual(len(agent.predict(QUERY)), 1)
            self.assertTrue(agent.last_traces[0].decision.fallback)


class CascadeTest(unittest.TestCase):
    def _cascade(self, confidence: float) -> tuple[CascadeMatcher, ScriptedBackend]:
        llm = FakeLLM(lambda p: {**pick_product("2527090000")(p), "confidence": confidence})
        reranker = LLMRerankMatcher(
            llm, retriever=LearnedFusionMatcher(n_candidates=5, n_folds=3), top_k=5, max_workers=1
        )
        backend = ScriptedBackend(
            lambda t, m: reply(
                tool_use("submit_answer", {"product_id": "0067310000", "confidence": 0.9, "reason": "r"})
            )
        )
        agent = AgentMatcher(backend, max_workers=1, cache_dir=None)
        return CascadeMatcher(reranker, agent, threshold=0.8).fit(PRODUCTS, HISTORY), backend

    def test_confident_rerank_is_kept_without_agent(self) -> None:
        cascade, backend = self._cascade(confidence=0.95)
        self.assertEqual(cascade.predict(QUERY), ["2527090000"])
        self.assertEqual(backend.calls, [])
        self.assertEqual(cascade.last_escalated, [False])

    def test_low_confidence_escalates_to_agent_with_hint(self) -> None:
        cascade, backend = self._cascade(confidence=0.3)
        self.assertEqual(cascade.predict(QUERY), ["0067310000"])
        self.assertEqual(cascade.last_escalated, [True])
        self.assertIn("low confidence", backend.calls[0][0]["content"])


if __name__ == "__main__":
    unittest.main()
