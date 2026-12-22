"""Unit tests for preprocessing, retrievers, matchers and metrics.

Run from the project root:  python -m unittest discover -s tests -v
Uses a tiny synthetic catalog so the suite runs in about a second.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.config import RetrievalConfig
from src.evaluate import evaluate_product_prediction, ranking_metrics
from src.matchers import HybridMatcher, LearnedFusionMatcher
from src.preprocessing import extract_codes, extract_dimensions, match_codes, normalize_text
from src.retrieval import default_retrievers

PRODUCTS = pd.DataFrame(
    {
        "product_id": ["0014220000", "2527090000", "0454500000", "0067310000", "45620900A1"],
        "name": [
            "DU Vario-Anschluss-Set für WC",
            "DU Wand-WC Starck 3 540 mm Tiefspüler, rimless, Durafix, weiß",
            "DU Waschtisch Vero 500 mm mit ÜL, mit HLB, 1 HL, weiß",
            "DU WC-Sitz D-Code ohne SoftClose Scharniere edelstahl, weiß",
            "DU WWC-Set Duravit No.1, TS rimless weiß",
        ],
        "description": [
            "Duravit Anschluss-Set",
            "Duravit Starck 3 Wand WC, Weiß Hochglanz, Tiefspüler, Spülrand: rimless",
            "Duravit Vero Waschtisch, Weiß Hochglanz, Rechteckig, Überlauf: Ja",
            "Duravit D-Code WC-Sitz, Weiß Hochglanz, Absenkautomatik: Nein",
            "Duravit No.1 Wand WC Set inkl. WC-Sitz",
        ],
        "category": ["Badzubehör & Accessoires", "Keramik", "Keramik", "WC-Sitze", "Aktionsset"],
    }
)


def requirements(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["requirement", "requirement_detail", "product_id"])


HISTORY = requirements(
    [(f"Wand-WC Starck 3 rimless {i}", "Tiefspüler wandhängend weiß", "2527090000") for i in range(6)]
    + [(f"Waschtisch Vero 500 {i}", "Waschtisch mit Überlauf und Hahnloch", "0454500000") for i in range(6)]
    + [(f"WC-Sitz D-Code {i}", "WC-Sitz ohne Absenkautomatik, Edelstahlscharniere", "0067310000") for i in range(6)]
)


class PreprocessingTest(unittest.TestCase):
    def test_normalize_folds_umlauts_and_symbols(self) -> None:
        self.assertEqual(normalize_text("Tiefspül-WC  Weiß\xa0Ü"), "tiefspuel wc weiss ue")
        self.assertEqual(normalize_text(float("nan")), "")

    def test_extract_codes_handles_dotted_and_alphanumeric(self) -> None:
        codes = extract_codes("Best.-Nr.: 0454.50.00.00 und 45620900a1, Höhe 400 mm")
        self.assertIn("0454500000", codes)
        self.assertIn("45620900A1", codes)
        self.assertNotIn("400", codes)

    def test_match_codes_exact_and_ambiguous_prefix(self) -> None:
        ids = ["0454500000", "0454500026", "2527090000"]
        hits = match_codes(["2527090000", "045450"], set(ids), sorted(ids))
        self.assertEqual(hits["2527090000"], 1.0)
        self.assertAlmostEqual(hits["0454500000"], 0.5)  # prefix shared by two products

    def test_extract_dimensions_ignores_long_codes(self) -> None:
        self.assertEqual(extract_dimensions("360x540x340mm #2527090000, 4,5 Liter"), {"360", "540", "340"})


class RetrieverContractTest(unittest.TestCase):
    def test_every_retriever_returns_bounded_matrix(self) -> None:
        queries = HISTORY.drop(columns="product_id").head(4)
        for retriever in default_retrievers(RetrievalConfig()):
            scores = retriever.fit(PRODUCTS, HISTORY).score(queries)
            self.assertEqual(scores.shape, (4, len(PRODUCTS)), retriever.name)
            self.assertTrue(np.all((scores >= 0) & (scores <= 1 + 1e-6)), retriever.name)


class MatcherContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.query = pd.DataFrame(
            {
                "requirement": ["WC-Sitz weiss", "Waschtisch Vero 500mm", None],
                "requirement_detail": ["D-Code ohne Absenkautomatik", np.nan, "Starck 3 Wand-WC #2527090000"],
            }
        )

    def _assert_contract(self, matcher) -> None:
        preds = matcher.predict(self.query)
        self.assertEqual(len(preds), len(self.query))
        self.assertTrue(all(isinstance(p, str) and p in set(PRODUCTS["product_id"]) for p in preds))
        self.assertEqual(preds[2], "2527090000")  # explicit order number wins
        self.assertEqual(matcher.predict(self.query.iloc[0:0]), [])

    def test_hybrid_matcher(self) -> None:
        self._assert_contract(HybridMatcher().fit(PRODUCTS, HISTORY))

    def test_hybrid_without_history(self) -> None:
        self._assert_contract(HybridMatcher().fit(PRODUCTS, None))

    def test_learned_fusion_matcher(self) -> None:
        self._assert_contract(LearnedFusionMatcher(n_candidates=5, n_folds=3, batch_size=2).fit(PRODUCTS, HISTORY))

    def test_missing_columns_raise(self) -> None:
        with self.assertRaises(ValueError):
            HybridMatcher().fit(PRODUCTS).predict(pd.DataFrame({"text": ["x"]}))

    def test_compatible_with_provided_evaluator(self) -> None:
        matcher = HybridMatcher().fit(PRODUCTS, HISTORY)
        self.assertGreater(evaluate_product_prediction(HISTORY, matcher.predict), 0.9)


class MetricsTest(unittest.TestCase):
    def test_ranking_metrics(self) -> None:
        m = ranking_metrics([["a", "b"], ["b", "a"], ["c", "d"]], ["a", "a", "x"], ks=(1, 2))
        self.assertAlmostEqual(m["accuracy@1"], 1 / 3)
        self.assertAlmostEqual(m["recall@2"], 2 / 3)
        self.assertAlmostEqual(m["mrr"], (1 + 0.5 + 0) / 3)


if __name__ == "__main__":
    unittest.main()
