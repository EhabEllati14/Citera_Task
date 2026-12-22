"""Unit tests for the LLM reranker (method 2) with an injected fake LLM: no network, no key."""

from __future__ import annotations

import re
import unittest
from collections.abc import Callable
from typing import Any

import pandas as pd

from src.llm import LLMClient
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher
from tests.test_method1 import HISTORY, PRODUCTS


class FakeLLM(LLMClient):
    """Answers with ``responder(user_prompt)``; records prompts for inspection."""

    model = "fake"

    def __init__(self, responder: Callable[[str], Any]) -> None:
        super().__init__()
        self.responder = responder
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict | None = None) -> dict[str, Any]:
        self.prompts.append(user)
        self.usage.add()
        result = self.responder(user)
        if isinstance(result, Exception):
            raise result
        return result


def pick_product(product_id: str) -> Callable[[str], dict]:
    """Responder that selects the candidate index whose line contains ``product_id``."""

    def responder(prompt: str) -> dict:
        for line in prompt.splitlines():
            match = re.match(r"\[(\d+)\] id=(\S+)", line)
            if match and match.group(2) == product_id:
                return {"choice": int(match.group(1)), "confidence": 0.9, "reason": "test"}
        return {"choice": 0}

    return responder


QUERY = pd.DataFrame({"requirement": ["WC-Sitz weiss", "Waschtisch"], "requirement_detail": ["D-Code", None]})


def make_matcher(llm: LLMClient, **kwargs) -> LLMRerankMatcher:
    retriever = LearnedFusionMatcher(n_candidates=5, n_folds=3)
    return LLMRerankMatcher(llm, retriever=retriever, top_k=5, max_workers=2, **kwargs).fit(PRODUCTS, HISTORY)


class LLMRerankTest(unittest.TestCase):
    def test_follows_valid_llm_choice(self) -> None:
        preds = make_matcher(FakeLLM(pick_product("45620900A1"))).predict(QUERY)
        self.assertEqual(preds, ["45620900A1", "45620900A1"])

    def test_invalid_answers_fall_back_to_retrieval(self) -> None:
        baseline = LearnedFusionMatcher(n_candidates=5, n_folds=3).fit(PRODUCTS, HISTORY).predict(QUERY)
        for bad in ({"choice": 99}, {"no_choice": 1}, {"choice": "abc"}, RuntimeError("API down")):
            matcher = make_matcher(FakeLLM(lambda _p, bad=bad: bad))
            self.assertEqual(matcher.predict(QUERY), baseline, bad)
            self.assertTrue(all(d.fallback for d in matcher.last_decisions))

    def test_contract_and_prompt_content(self) -> None:
        llm = FakeLLM(pick_product("0067310000"))
        matcher = make_matcher(llm)
        ranked = matcher.rank(QUERY, k=3)
        self.assertEqual([len(r) for r in ranked], [3, 3])
        self.assertEqual(ranked[0][0].product_id, "0067310000")
        self.assertEqual(len({c.product_id for c in ranked[0]}), 3)  # no duplicates after reordering
        self.assertIn("REQUIREMENT HEADLINE: WC-Sitz weiss", llm.prompts[0])
        self.assertIn("Similar past requirements", llm.prompts[0])  # few-shot examples included
        self.assertEqual(matcher.predict(QUERY.iloc[0:0]), [])


if __name__ == "__main__":
    unittest.main()
