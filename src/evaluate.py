from typing import Iterable, Callable

import pandas as pd


def accuracy(preds: Iterable, targets: Iterable) -> float:
    """
    Computes the accuracy (percentage of matching strings) between two iterables.
    Args:
        preds (Iterable[str]): Predicted values.
        targets (Iterable[str]): Target values.
    Returns:
        float: Accuracy as a percentage.
    """
    preds = list(preds)
    targets = list(targets)
    if len(preds) != len(targets):
        raise ValueError("Input iterables must have the same length.")
    matches = sum(p == t for p, t in zip(preds, targets))
    return matches / len(preds) if preds else 0.0


def evaluate_product_prediction(data: pd.DataFrame, predict_product_id: Callable[[pd.DataFrame], Iterable[str]]) -> float:
    """
    Applies a function to the DataFrame and computes accuracy against the 'product_id' column.

    Args:
        data (pd.DataFrame): Input DataFrame.
        predict (Callable): Function to apply to the DataFrame. Should return an iterable of predicted product_ids.

    Returns:
        float: Accuracy as a percentage.
    """
    preds = predict_product_id(data[['requirement', 'requirement_detail']])
    targets = data['product_id']
    return accuracy(preds, targets)


# ---------------------------------------------------------------------------
# Extended evaluation framework (added): ranking metrics + leakage-free splits.
# ---------------------------------------------------------------------------
from collections.abc import Iterator, Sequence  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import KFold, train_test_split  # noqa: E402

from src.config import N_FOLDS, RANDOM_SEED, TEST_SIZE  # noqa: E402

DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10, 20)


def ranking_metrics(
    ranked_ids: Sequence[Sequence[str]], targets: Iterable[str], ks: Sequence[int] = DEFAULT_KS
) -> dict[str, float]:
    """Accuracy@1, Recall@k and MRR for ranked candidate lists.

    Recall@k (is the true product among the top k?) is the ceiling any
    reranker on top of these candidates can reach.
    """
    targets = list(targets)
    if len(ranked_ids) != len(targets):
        raise ValueError("ranked_ids and targets must have the same length.")
    if not targets:
        return {}
    ranks = []
    for cands, target in zip(ranked_ids, targets):
        cands = list(cands)
        ranks.append(cands.index(target) + 1 if target in cands else np.inf)
    ranks_arr = np.asarray(ranks, dtype=float)
    metrics = {"accuracy@1": float(np.mean(ranks_arr == 1))}
    for k in ks:
        if k > 1:
            metrics[f"recall@{k}"] = float(np.mean(ranks_arr <= k))
    metrics["mrr"] = float(np.mean(np.where(np.isfinite(ranks_arr), 1.0 / ranks_arr, 0.0)))
    return metrics


def holdout_split(
    data: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed train/test split shared by every method so results are comparable.

    Not stratified on purpose: ~half of the products occur only once, and a
    realistic test set must contain products never seen in the history.
    """
    train, test = train_test_split(data, test_size=test_size, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def kfold_splits(
    data: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = RANDOM_SEED
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train, validation) folds for tuning on the training part only."""
    for train_idx, val_idx in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(data):
        yield data.iloc[train_idx].reset_index(drop=True), data.iloc[val_idx].reset_index(drop=True)
