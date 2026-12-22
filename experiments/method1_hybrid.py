"""Method 1 experiments: hybrid retrieval — baselines, CV weight tuning, ablation.

Run from the project root:  python -m experiments.method1_hybrid

Protocol (leakage-free):
1. Fixed 80/20 hold-out split (same split for methods 1-3).
2. Fusion weights tuned by 5-fold CV on the 80% training part only;
   the history index of each fold is built from that fold's training rows only.
3. Final model fit on the full training part, evaluated once on the 20% test.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, HybridWeights, RetrievalConfig
from src.evaluate import holdout_split, kfold_splits, ranking_metrics
from src.load_data import load_products, load_requirements
from src.matchers import HybridMatcher, LearnedFusionMatcher, ProductMatcher

GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
N_PASSES = 3
TOP_K = 20


def evaluate_signals(
    matcher: HybridMatcher, signals: dict[str, np.ndarray], targets: pd.Series, weights: HybridWeights
) -> dict[str, float]:
    ranked = matcher.rank_from_scores(HybridMatcher.fuse(signals, weights), TOP_K)
    return ranking_metrics([[c.product_id for c in cands] for cands in ranked], targets)


def objective(metrics: dict[str, float]) -> float:
    """Top-1 accuracy first; MRR breaks ties."""
    return metrics["accuracy@1"] + 0.01 * metrics["mrr"]


def tune_weights(train: pd.DataFrame, products: pd.DataFrame, start: HybridWeights) -> tuple[HybridWeights, float]:
    """Coordinate ascent over the weight grid, maximising mean CV objective."""
    folds = []
    for fold_train, fold_val in kfold_splits(train):
        matcher = HybridMatcher().fit(products, fold_train)
        folds.append((matcher, matcher.signal_scores(fold_val), fold_val["product_id"]))

    def cv_score(weights: HybridWeights) -> float:
        return float(np.mean([objective(evaluate_signals(m, s, t, weights)) for m, s, t in folds]))

    best, best_score = start, cv_score(start)
    for _ in range(N_PASSES):
        improved = False
        for name in start.as_dict():
            for value in GRID:
                candidate = replace(best, **{name: value})
                if all(v == 0 for v in candidate.as_dict().values()):
                    continue
                score = cv_score(candidate)
                if score > best_score + 1e-9:
                    best, best_score, improved = candidate, score, True
        if not improved:
            break
    return best, best_score


def cross_validate_matchers(
    products: pd.DataFrame,
    requirements: pd.DataFrame,
    factories: dict[str, Callable[[], ProductMatcher]],
) -> pd.DataFrame:
    """Mean +/- std of ranking metrics over K folds; each fold fits on its own train part."""
    per_fold: dict[str, list[dict[str, float]]] = {name: [] for name in factories}
    for fold_train, fold_test in kfold_splits(requirements):
        for name, make in factories.items():
            matcher = make().fit(products, fold_train)
            ranked = matcher.rank(fold_test, k=TOP_K)
            per_fold[name].append(
                ranking_metrics([[c.product_id for c in cands] for cands in ranked], fold_test["product_id"])
            )
    summary = {}
    for name, folds in per_fold.items():
        frame = pd.DataFrame(folds)
        summary[name] = {
            col: f"{frame[col].mean():.3f} +/- {frame[col].std():.3f}"
            for col in ("accuracy@1", "recall@5", "recall@20", "mrr")
        }
    return pd.DataFrame(summary).T


def main() -> None:
    t0 = time.perf_counter()
    products, requirements = load_products(), load_requirements()
    train, test = holdout_split(requirements)
    print(f"products={len(products)}  train={len(train)}  test={len(test)}")
    unseen = ~test["product_id"].isin(train["product_id"])
    print(f"test rows whose product never appears in train: {unseen.mean():.1%}")

    # --- Fit once on the full training part; signals on the test set are reused below.
    matcher = HybridMatcher().fit(products, train)
    test_signals = matcher.signal_scores(test)
    targets = test["product_id"]
    names = list(HybridWeights().as_dict())
    rows: dict[str, dict[str, float]] = {}

    # --- 1) Single-signal baselines (each retriever on its own).
    zero = HybridWeights(**{n: 0.0 for n in names})
    for name in names:
        rows[f"only {name}"] = evaluate_signals(matcher, test_signals, targets, replace(zero, **{name: 1.0}))
    rows["rule: mentioned code, else BM25"] = evaluate_signals(
        matcher, test_signals, targets, replace(zero, code=1.0, bm25=0.01)
    )
    rows["hybrid (default weights)"] = evaluate_signals(matcher, test_signals, targets, HybridWeights())

    # --- 2) CV-tuned weights (training data only).
    tuned, cv_obj = tune_weights(train, products, HybridWeights())
    print(f"tuned weights (CV objective {cv_obj:.4f}): {tuned.as_dict()}")
    rows["hybrid (CV-tuned weights)"] = evaluate_signals(matcher, test_signals, targets, tuned)

    # --- 3) Leave-one-signal-out ablation of the tuned model.
    for name in names:
        if tuned.as_dict()[name] > 0:
            rows[f"tuned - without {name}"] = evaluate_signals(
                matcher, test_signals, targets, replace(tuned, **{name: 0.0})
            )

    # --- 4) Learned fusion (learning-to-rank on top of the hybrid candidates).
    ltr = LearnedFusionMatcher().fit(products, train)
    final_ids = [[c.product_id for c in cands] for cands in ltr.rank(test, k=TOP_K)]
    rows["learned fusion (LTR, final method 1)"] = ranking_metrics(final_ids, targets)

    # --- 5) Seen vs unseen products (generalisation to new catalog items).
    for label, mask in (("seen in history", ~unseen), ("unseen in history", unseen)):
        idx = np.flatnonzero(mask.to_numpy())
        rows[f"LTR - test subset: {label} (n={len(idx)})"] = ranking_metrics(
            [final_ids[i] for i in idx], targets.iloc[idx]
        )

    table = pd.DataFrame(rows).T[["accuracy@1", "recall@3", "recall@5", "recall@10", "recall@20", "mrr"]]
    pd.set_option("display.width", 200)
    print("\nHeld-out test results (n=%d):\n" % len(test))
    print(table.round(3).to_string())

    # --- 6) Robustness check: 5-fold CV over all 1000 labeled rows (less noisy than n=200).
    cv_table = cross_validate_matchers(
        products,
        requirements,
        {
            "hybrid (default weights)": lambda: HybridMatcher(),
            # weights were tuned on the hold-out train rows, which overlap these CV
            # test folds -> this row is slightly optimistic; shown for reference only.
            "hybrid (tuned weights, optimistic)": lambda: HybridMatcher(weights=tuned),
            "learned fusion (LTR)": lambda: LearnedFusionMatcher(),
        },
    )
    print("\n5-fold CV over all labeled data (mean +/- std):\n")
    print(cv_table.to_string())

    # --- Error analysis sample.
    errors = test.assign(pred=[ids[0] for ids in final_ids])
    errors = errors[errors["pred"] != errors["product_id"]]
    name_of = products.set_index("product_id")["name"]
    errors = errors.assign(
        true_name=errors["product_id"].map(name_of), pred_name=errors["pred"].map(name_of)
    )[["requirement", "product_id", "true_name", "pred", "pred_name"]]

    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "method1_results.csv")
    cv_table.to_csv(RESULTS_DIR / "method1_cv_results.csv")
    errors.to_csv(RESULTS_DIR / "method1_errors.csv", index=False)
    (RESULTS_DIR / "method1_tuned_weights.json").write_text(json.dumps(tuned.as_dict(), indent=2))
    print(f"\nerrors: {len(errors)} -> results/method1_errors.csv   ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
