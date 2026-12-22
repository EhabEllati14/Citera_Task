"""Product matchers: the common interface of all methods plus method 1 (hybrid retrieval).

``ProductMatcher`` is the single protocol every method implements
(Template Method: subclasses implement ``rank``; ``predict`` is shared). Methods
2 and 3 reuse ``HybridMatcher.rank`` as their candidate generator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import HybridWeights, RetrievalConfig
from src.retrieval import Retriever, default_retrievers

REQUIRED_COLUMNS = ("requirement", "requirement_detail")


@dataclass(frozen=True)
class Candidate:
    """A ranked product suggestion for one requirement."""

    product_id: str
    score: float


def validate_requirements(df: pd.DataFrame) -> None:
    """Fail fast with a clear message if the input does not follow the contract."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")


class ProductMatcher(ABC):
    """Common interface: fit on the catalog (+ history), then rank / predict."""

    @abstractmethod
    def fit(self, products: pd.DataFrame, labeled: pd.DataFrame | None = None) -> ProductMatcher:
        """Index the catalog; ``labeled`` = past requirements with ``product_id`` (training data only)."""

    @abstractmethod
    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        """Top-``k`` candidates per requirement, best first."""

    def predict(self, df: pd.DataFrame) -> list[str]:
        """Top-1 product id per requirement, in input order."""
        validate_requirements(df)
        if df.empty:
            return []
        return [cands[0].product_id for cands in self.rank(df, k=1)]


class HybridMatcher(ProductMatcher):
    """Method 1: weighted fusion of lexical, historical and structured signals.

    Each retriever yields a score matrix in [0, 1]; the final score is the
    weighted sum. Signals can be computed once with :meth:`signal_scores` and
    re-fused cheaply with any weights (used for tuning and ablations).
    """

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        retrievers: Sequence[Retriever] | None = None,
        weights: HybridWeights | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.retrievers: list[Retriever] = list(retrievers) if retrievers else default_retrievers(self.config)
        self.weights: HybridWeights = weights or self.config.weights
        self._product_ids: np.ndarray | None = None

    def fit(self, products: pd.DataFrame, labeled: pd.DataFrame | None = None) -> HybridMatcher:
        products = products.reset_index(drop=True)
        if products["product_id"].duplicated().any():
            raise ValueError("Catalog contains duplicate product_id values.")
        self._product_ids = products["product_id"].astype(str).to_numpy()
        for retriever in self.retrievers:
            retriever.fit(products, labeled)
        return self

    @property
    def product_ids(self) -> np.ndarray:
        if self._product_ids is None:
            raise RuntimeError("HybridMatcher must be fitted before use.")
        return self._product_ids

    def signal_scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Raw per-signal score matrices, keyed by retriever name."""
        validate_requirements(df)
        df = df.reset_index(drop=True)
        return {r.name: r.score(df) for r in self.retrievers}

    @staticmethod
    def fuse(signals: dict[str, np.ndarray], weights: HybridWeights) -> np.ndarray:
        """Weighted sum of the signal matrices (signals without a weight are ignored)."""
        weight_of = weights.as_dict()
        fused: np.ndarray | None = None
        for name, scores in signals.items():
            w = weight_of.get(name, 0.0)
            if w == 0.0:
                continue
            fused = w * scores if fused is None else fused + w * scores
        if fused is None:
            raise ValueError("All fusion weights are zero.")
        return fused

    def rank_from_scores(self, fused: np.ndarray, k: int) -> list[list[Candidate]]:
        """Turn a fused score matrix into top-``k`` candidate lists (O(n·m) via argpartition)."""
        k = min(k, fused.shape[1])
        top = np.argpartition(-fused, k - 1, axis=1)[:, :k]
        ranked: list[list[Candidate]] = []
        for q, cols in enumerate(top):
            cols = cols[np.argsort(-fused[q, cols], kind="stable")]
            ranked.append([Candidate(str(self.product_ids[c]), float(fused[q, c])) for c in cols])
        return ranked

    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        if df.empty:
            return []
        return self.rank_from_scores(self.fuse(self.signal_scores(df), self.weights), k)


class LearnedFusionMatcher(ProductMatcher):
    """Method 1 (final): hybrid retrieval with *learned* fusion (learning-to-rank).

    Stage 1: :class:`HybridMatcher` proposes ``n_candidates`` products per query.
    Stage 2: a gradient-boosted classifier re-scores each (query, candidate)
    pair from features describing how every signal rates the candidate
    (raw score, rank, gap to the best). It learns interactions a linear
    weighting cannot, e.g. "a mentioned code wins unless the headline says
    WC-Sitz and the code is a toilet".

    Training rows are generated out-of-fold: the history index used for a
    training query never contains that query, mirroring inference on new data.
    Without labeled data it degrades gracefully to the linear hybrid ranking.
    """

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        n_candidates: int = 50,
        n_folds: int = 5,
        seed: int = 42,
        batch_size: int = 256,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.batch_size = batch_size
        self.n_candidates = n_candidates
        self.n_folds = n_folds
        self.seed = seed
        self.base = HybridMatcher(self.config)
        self._model = None
        self._signal_names: list[str] = []

    # ---- feature engineering -------------------------------------------------
    def _features(self, signals: dict[str, np.ndarray], fused: np.ndarray, cand_cols: np.ndarray) -> np.ndarray:
        """Feature tensor of shape (n_queries, n_candidates, n_features)."""
        rows = np.arange(cand_cols.shape[0])[:, None]
        blocks = []
        for name in self._signal_names:
            s = signals[name]
            cand = s[rows, cand_cols]
            best = s.max(axis=1, keepdims=True)
            # rank of each candidate under this signal (1 = best), via count of strictly better scores
            rank = (s[:, None, :] > cand[:, :, None]).sum(axis=2) + 1
            blocks += [cand, best - cand, np.log1p(rank)]
        f_cand = fused[rows, cand_cols]
        blocks += [
            f_cand,
            fused.max(axis=1, keepdims=True) - f_cand,
            np.log1p(np.argsort(np.argsort(-f_cand, axis=1), axis=1)),
        ]
        n_codes = (
            (signals["code"] > 0).sum(axis=1, keepdims=True) if "code" in signals else np.zeros_like(f_cand[:, :1])
        )
        blocks.append(np.broadcast_to(n_codes, f_cand.shape))
        return np.stack([np.broadcast_to(b, f_cand.shape) for b in blocks], axis=2).astype(np.float32)

    def _candidates(self, df: pd.DataFrame, base: HybridMatcher):
        signals = base.signal_scores(df)
        fused = HybridMatcher.fuse(signals, base.weights)
        k = min(self.n_candidates, fused.shape[1])
        cand_cols = np.argpartition(-fused, k - 1, axis=1)[:, :k]
        return signals, fused, cand_cols

    # ---- ProductMatcher API --------------------------------------------------
    def fit(self, products: pd.DataFrame, labeled: pd.DataFrame | None = None) -> LearnedFusionMatcher:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import KFold

        products = products.reset_index(drop=True)
        self._signal_names = [r.name for r in self.base.retrievers]
        self.base.fit(products, labeled)
        if labeled is None or len(labeled) < 2 * self.n_folds:
            self._model = None  # not enough history: fall back to linear fusion
            return self

        labeled = labeled.reset_index(drop=True)
        col_of = {pid: i for i, pid in enumerate(products["product_id"].astype(str))}
        X_parts, y_parts = [], []
        for tr_idx, va_idx in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(labeled):
            fold_base = HybridMatcher(self.config).fit(products, labeled.iloc[tr_idx])
            fold_val = labeled.iloc[va_idx].reset_index(drop=True)
            signals, fused, cand_cols = self._candidates(fold_val, fold_base)
            target_cols = fold_val["product_id"].map(col_of).to_numpy()
            X_parts.append(self._features(signals, fused, cand_cols).reshape(-1, self._n_features()))
            y_parts.append((cand_cols == target_cols[:, None]).ravel())
        X, y = np.concatenate(X_parts), np.concatenate(y_parts)
        self._model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=self.seed
        ).fit(X, y)
        return self

    def _n_features(self) -> int:
        return 3 * len(self._signal_names) + 4

    def rank(self, df: pd.DataFrame, k: int = 10) -> list[list[Candidate]]:
        validate_requirements(df)
        if df.empty:
            return []
        if self._model is None:
            return self.base.rank(df, k)
        df = df.reset_index(drop=True)
        ranked: list[list[Candidate]] = []
        # Chunking bounds peak memory (rank features are O(chunk x candidates x catalog)).
        for start in range(0, len(df), self.batch_size):
            ranked.extend(self._rank_batch(df.iloc[start : start + self.batch_size].reset_index(drop=True), k))
        return ranked

    def _rank_batch(self, df: pd.DataFrame, k: int) -> list[list[Candidate]]:
        signals, fused, cand_cols = self._candidates(df, self.base)
        feats = self._features(signals, fused, cand_cols)
        proba = self._model.predict_proba(feats.reshape(-1, feats.shape[2]))[:, 1].reshape(cand_cols.shape)
        ids = self.base.product_ids
        k = min(k, cand_cols.shape[1])
        order = np.argsort(-proba, axis=1, kind="stable")[:, :k]
        return [[Candidate(str(ids[cand_cols[q, j]]), float(proba[q, j])) for j in order[q]] for q in range(len(df))]
