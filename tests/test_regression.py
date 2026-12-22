"""Accuracy regression gate on the real data (runs in CI, ~15 s).

Fits method 1 on the fixed training split only and scores the hold-out split with
the provided, unmodified evaluator. Fails if a change silently degrades accuracy.
"""

from __future__ import annotations

import unittest

from src.evaluate import evaluate_product_prediction, holdout_split
from src.load_data import load_products, load_requirements
from src.tasks import build_method1_matcher, predict_product_id, predict_product_id_hybrid

MIN_HOLDOUT_ACCURACY = 0.45  # measured: 0.52 (see RESULTS.md)


class Method1RegressionTest(unittest.TestCase):
    def test_data_contract(self) -> None:
        products, requirements = load_products(), load_requirements()
        self.assertFalse(products["product_id"].duplicated().any())
        self.assertTrue(requirements["product_id"].isin(products["product_id"]).all())
        self.assertTrue(products["product_id"].str.len().ge(10).all())  # leading zeros preserved

    def test_holdout_accuracy(self) -> None:
        train, test = holdout_split(load_requirements())
        accuracy = evaluate_product_prediction(test, build_method1_matcher(train).predict)
        self.assertGreaterEqual(accuracy, MIN_HOLDOUT_ACCURACY)


class DeliverableContractTest(unittest.TestCase):
    def test_deliverables_are_exported_with_required_signature(self) -> None:
        import inspect

        for fn in (predict_product_id, predict_product_id_hybrid):
            self.assertEqual(list(inspect.signature(fn).parameters), ["df"])


if __name__ == "__main__":
    unittest.main()
