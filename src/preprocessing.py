"""Text normalisation and structured-signal extraction (product codes, dimensions).

All functions are pure and deterministic, so they are trivially testable and
safe to call on any new requirement data.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable

import pandas as pd

from src.config import ABBREVIATIONS, STOPWORDS

_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "é": "e", "è": "e"})
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_DOTTED_DIGITS = re.compile(r"(?<=\d)[.\s](?=\d{2,}\b)")  # "0454.50.00" -> "04545000"
# Product codes: 6-15 alphanumerics starting with a digit, e.g. 2527090000, 45620900A1.
_CODE = re.compile(r"(?<![A-Za-z0-9])\d[0-9A-Za-z]{5,14}(?![A-Za-z0-9])")
# Dimensions: 3-4 digit numbers (mm), e.g. 600 x 460, 1700x750x480, B/T 500/470.
_DIMENSION = re.compile(r"(?<![\d,.])(\d{3,4})(?![\d,])")
_MIN_PREFIX_LEN = 6


def normalize_text(text: object) -> str:
    """Lower-case, fold umlauts/accents and collapse to space-separated alnum tokens."""
    if not isinstance(text, str) or not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower().translate(_UMLAUTS)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM.sub(" ", text).strip()


def expand_abbreviations(normalized: str) -> str:
    """Expand catalog abbreviations (e.g. ``hwb`` -> ``handwaschbecken``)."""
    return " ".join(ABBREVIATIONS.get(tok, tok) for tok in normalized.split())


def tokenize(normalized: str) -> list[str]:
    """Word tokens without boilerplate stopwords; used by BM25."""
    return [tok for tok in normalized.split() if tok not in STOPWORDS and len(tok) > 1]


def requirement_text(df: pd.DataFrame) -> pd.Series:
    """Full raw text of each requirement (headline + detail), robust to NaNs."""
    headline = df["requirement"].fillna("").astype(str)
    detail = df["requirement_detail"].fillna("").astype(str)
    return (headline + " . " + detail).str.replace("\xa0", " ", regex=False)


def product_text(products: pd.DataFrame) -> pd.Series:
    """Searchable document per product: name (abbreviations expanded) + description + category."""
    name = products["name"].map(normalize_text).map(expand_abbreviations)
    rest = (products["description"].fillna("") + " " + products["category"].fillna("")).map(normalize_text)
    return name + " " + rest


def extract_codes(text: str) -> list[str]:
    """Candidate product codes mentioned in raw text, upper-cased, in order of appearance."""
    if not text:
        return []
    compact = _DOTTED_DIGITS.sub("", text)
    seen: dict[str, None] = {}
    for match in _CODE.findall(compact):
        seen.setdefault(match.upper(), None)
    return list(seen)


def match_codes(codes: Iterable[str], catalog_ids: set[str], sorted_ids: list[str]) -> dict[str, float]:
    """Map mentioned codes to catalog ids.

    An exact id mention scores 1.0. A numeric prefix of at least 6 digits
    (e.g. ``045450`` for ``0454500000``) scores ``1 / n_matches``, so ambiguous
    prefixes contribute less.
    """
    hits: dict[str, float] = {}
    for code in codes:
        if code in catalog_ids:
            hits[code] = 1.0
            continue
        if len(code) < _MIN_PREFIX_LEN or not code.isdigit():
            continue
        start = bisect_left(sorted_ids, code)
        matches = []
        for pid in sorted_ids[start:]:
            if not pid.startswith(code):
                break
            matches.append(pid)
        for pid in matches:
            hits[pid] = max(hits.get(pid, 0.0), 1.0 / len(matches))
    return hits


def extract_dimensions(text: str) -> set[str]:
    """3-4 digit numbers (typical mm dimensions) found in text."""
    if not text:
        return set()
    # The digit lookarounds already skip numbers embedded in long product codes.
    return set(_DIMENSION.findall(text))
