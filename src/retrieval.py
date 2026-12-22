"""Retrievers (Strategy pattern): each scores every catalog product for every query.

Contract shared by all retrievers:

* ``fit(products, labeled)`` builds the index. ``labeled`` is the training part of
  ``requirements.csv`` (with ``product_id``) and is only used by retrievers that
  learn from historical matches. Pass only training data to avoid leakage.
* ``score(df)`` returns a dense ``float32`` array of shape
  ``(len(df), len(products))`` with values in ``[0, 1]``; columns follow the
  row order of ``products``.

Everything is vectorised with sparse matrices: one query batch costs a single
sparse matrix product per retriever.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.config import RetrievalConfig
from src.preprocessing import (
    expand_abbreviations,
    extract_codes,
    extract_dimensions,
    match_codes,
    normalize_text,
    product_text,
    requirement_text,
    tokenize,
)


def _row_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale each row to [0, 1] by its maximum (rows of zeros stay zero)."""
    row_max = scores.max(axis=1, keepdims=True)
    return np.divide(scores, row_max, out=np.zeros_like(scores), where=row_max > 0)


def _normalized_requirements(df: pd.DataFrame) -> list[str]:
    return [expand_abbreviations(normalize_text(t)) for t in requirement_text(df)]


class Retriever(ABC):
    """Base class of all retrieval strategies."""

    name: str = "retriever"

    def __init__(self) -> None:
        self._n_products: int = 0

    @abstractmethod
    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "Retriever":
        """Build the index over ``products`` (and optionally labeled history)."""

    @abstractmethod
    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return a ``(len(df), n_products)`` score matrix in ``[0, 1]``."""

    def _check_fitted(self) -> None:
        if self._n_products == 0:
            raise RuntimeError(f"{type(self).__name__} must be fitted before scoring.")


class BM25Retriever(Retriever):
    """Okapi BM25 over word tokens of the product documents (sparse implementation)."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__()
        self.k1, self.b = k1, b
        self._vectorizer = CountVectorizer(analyzer=tokenize)
        self._weights: Optional[sparse.csr_matrix] = None  # (n_products, vocab)

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "BM25Retriever":
        tf = self._vectorizer.fit_transform(product_text(products)).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        doc_freq = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((n_docs - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        length_norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        # BM25 term weight: idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf.data = idf[tf.indices] * tf.data * (self.k1 + 1) / (tf.data + length_norm[rows])
        self._weights = tf
        self._n_products = n_docs
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        queries = self._vectorizer.transform(_normalized_requirements(df))
        queries.data[:] = 1.0  # each query term counts once
        return _row_max_normalize((queries @ self._weights.T).toarray().astype(np.float32))


class CharTfidfRetriever(Retriever):
    """Cosine similarity of character n-gram TF-IDF vectors.

    Character n-grams are robust to German compounds, typos, inflection and
    abbreviations ("Tiefspül-WC" vs "Tiefspüler").

    ``query_field='headline'`` matches only the short ``requirement`` against the
    product *name*; this disambiguates requirements that mention several
    products (e.g. a WC seat whose text also cites the matching toilet).
    """

    def __init__(self, ngram_range: tuple[int, int] = (3, 5), query_field: str = "full") -> None:
        super().__init__()
        if query_field not in {"full", "headline"}:
            raise ValueError("query_field must be 'full' or 'headline'")
        self.query_field = query_field
        self.name = "char_tfidf" if query_field == "full" else "headline"
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
        self._doc_matrix: Optional[sparse.csr_matrix] = None

    def _queries(self, df: pd.DataFrame) -> list[str]:
        if self.query_field == "headline":
            return [expand_abbreviations(normalize_text(t)) for t in df["requirement"].fillna("")]
        return _normalized_requirements(df)

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "CharTfidfRetriever":
        if self.query_field == "headline":
            docs = products["name"].map(normalize_text).map(expand_abbreviations)
        else:
            docs = product_text(products)
        self._doc_matrix = self._vectorizer.fit_transform(docs)
        self._n_products = self._doc_matrix.shape[0]
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        queries = self._vectorizer.transform(self._queries(df))
        return (queries @ self._doc_matrix.T).toarray().astype(np.float32)


class HistoryRetriever(Retriever):
    """k-nearest-neighbour over *past labeled requirements*.

    Tenders are repetitive: a new requirement that resembles an old one most
    likely needs the same product. A product's score is the highest similarity
    among the ``top_k`` nearest past requirements labeled with it.
    """

    name = "history"

    def __init__(self, top_k: int = 5, ngram_range: tuple[int, int] = (3, 5)) -> None:
        super().__init__()
        self.top_k = top_k
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
        self._history_matrix: Optional[sparse.csr_matrix] = None
        self._history_cols: Optional[np.ndarray] = None  # product column of each past requirement
        self._history_rows: Optional[pd.DataFrame] = None  # the labeled rows themselves (for few-shot)

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "HistoryRetriever":
        self._n_products = len(products)
        if labeled is None or labeled.empty:
            self._history_matrix = None
            return self
        col_of = {pid: i for i, pid in enumerate(products["product_id"])}
        known = labeled["product_id"].isin(col_of)
        labeled = labeled[known]
        self._history_matrix = self._vectorizer.fit_transform(_normalized_requirements(labeled))
        self._history_cols = labeled["product_id"].map(col_of).to_numpy()
        self._history_rows = labeled.reset_index(drop=True)
        return self

    def nearest_examples(self, df: pd.DataFrame, k: int = 3) -> list[pd.DataFrame]:
        """The ``k`` most similar past labeled requirements per query (best first).

        Used as few-shot examples by the LLM reranker; empty frames without history.
        """
        self._check_fitted()
        if self._history_matrix is None:
            return [pd.DataFrame() for _ in range(len(df))]
        sims = (self._vectorizer.transform(_normalized_requirements(df)) @ self._history_matrix.T).toarray()
        k = min(k, sims.shape[1])
        top = np.argsort(-sims, axis=1)[:, :k]
        return [self._history_rows.iloc[row].assign(similarity=sims[q, row]) for q, row in enumerate(top)]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        scores = np.zeros((len(df), self._n_products), dtype=np.float32)
        if self._history_matrix is None:
            return scores
        sims = (self._vectorizer.transform(_normalized_requirements(df)) @ self._history_matrix.T).toarray()
        k = min(self.top_k, sims.shape[1])
        neighbours = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for q, row in enumerate(neighbours):
            for h in row:
                col = self._history_cols[h]
                scores[q, col] = max(scores[q, col], sims[q, h])
        return scores


class CodeRetriever(Retriever):
    """Exact (1.0) or prefix (1/n) matches of product codes mentioned in the text."""

    name = "code"

    def __init__(self) -> None:
        super().__init__()
        self._col_of: dict[str, int] = {}
        self._sorted_ids: list[str] = []

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "CodeRetriever":
        ids = products["product_id"].astype(str).str.upper().tolist()
        self._col_of = {pid: i for i, pid in enumerate(ids)}
        self._sorted_ids = sorted(ids)
        self._n_products = len(ids)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        scores = np.zeros((len(df), self._n_products), dtype=np.float32)
        catalog = set(self._col_of)
        for q, text in enumerate(requirement_text(df)):
            for pid, value in match_codes(extract_codes(text), catalog, self._sorted_ids).items():
                scores[q, self._col_of[pid]] = value
        return scores


class DimensionRetriever(Retriever):
    """Share of a product's dimensions (3-4 digit mm values) found in the requirement."""

    name = "dimensions"

    def __init__(self) -> None:
        super().__init__()
        self._vectorizer = CountVectorizer(analyzer=sorted, binary=True)
        self._product_dims: Optional[sparse.csr_matrix] = None
        self._dims_per_product: Optional[np.ndarray] = None

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "DimensionRetriever":
        dims = (products["name"].fillna("") + " " + products["description"].fillna("")).map(extract_dimensions)
        self._product_dims = self._vectorizer.fit_transform(dims).astype(np.float32)
        self._dims_per_product = np.asarray(self._product_dims.sum(axis=1)).ravel()
        self._n_products = len(products)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        query_dims = self._vectorizer.transform(requirement_text(df).map(extract_dimensions)).astype(np.float32)
        overlap = (query_dims @ self._product_dims.T).toarray()
        denom = np.maximum(self._dims_per_product, 1.0)[None, :]
        return (overlap / denom).astype(np.float32)


class PopularityPrior(Retriever):
    """How often a product was chosen historically (log-scaled to [0, 1]).

    A weak prior that breaks ties between near-identical variants in favour of
    the variant customers actually order (e.g. standard white vs. special colours).
    """

    name = "prior"

    def __init__(self) -> None:
        super().__init__()
        self._prior: Optional[np.ndarray] = None

    def fit(self, products: pd.DataFrame, labeled: Optional[pd.DataFrame] = None) -> "PopularityPrior":
        self._n_products = len(products)
        counts = np.zeros(self._n_products, dtype=np.float32)
        if labeled is not None and not labeled.empty:
            col_of = {pid: i for i, pid in enumerate(products["product_id"])}
            for pid, n in labeled["product_id"].value_counts().items():
                if pid in col_of:
                    counts[col_of[pid]] = n
        logged = np.log1p(counts)
        self._prior = logged / logged.max() if logged.max() > 0 else logged
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return np.broadcast_to(self._prior, (len(df), self._n_products)).copy()


def default_retrievers(config: RetrievalConfig) -> list[Retriever]:
    """The full signal set used by the hybrid matcher (method 1)."""
    return [
        BM25Retriever(k1=config.bm25_k1, b=config.bm25_b),
        CharTfidfRetriever(ngram_range=config.char_ngram_range, query_field="full"),
        CharTfidfRetriever(ngram_range=config.char_ngram_range, query_field="headline"),
        HistoryRetriever(top_k=config.history_top_k, ngram_range=config.char_ngram_range),
        CodeRetriever(),
        DimensionRetriever(),
        PopularityPrior(),
    ]
