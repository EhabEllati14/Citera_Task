"""Central configuration: paths, random seed, domain vocabulary and fusion weights.

Every tunable constant lives here so experiments never hard-code values in logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2  # fixed hold-out shared by every method (fair comparison)
N_FOLDS: int = 5  # cross-validation on the training part, used for tuning

# Abbreviations used in the catalog's product names, expanded so that lexical
# retrievers can match the full words used in tender texts.
ABBREVIATIONS: dict[str, str] = {
    "du": "duravit",
    "hwb": "handwaschbecken",
    "wt": "waschtisch",
    "wwc": "wand wc",
    "swc": "stand wc",
    "bw": "badewanne",
    "ts": "tiefspueler",
    "ul": "ueberlauf",
    "uel": "ueberlauf",
    "hlb": "hahnlochbank",
    "hl": "hahnloch",
    "o": "ohne",
    "m": "mit",
    "wg": "wondergliss",
    "btw": "bodenstehend",
    "abg": "abgang",
    "waagr": "waagerecht",
    "senkr": "senkrecht",
    "bef": "befestigung",
    "inkl": "inklusive",
    "absenk": "absenkautomatik",
    "absenkautom": "absenkautomatik",
    "softclose": "absenkautomatik",
    "eb": "einbau",
    "rks": "rueckenschraege",
    "rueckenschr": "rueckenschraege",
    "zul": "zulauf",
    "v": "von",
    "h": "hinten",
}

# Tender boilerplate that carries no product information.
STOPWORDS: frozenset[str] = frozenset(
    """
    und oder mit ohne der die das den dem des ein eine einer eines einem einen
    fuer von vom zum zur im in an auf aus bei bis als nach ueber unter
    liefern montieren montiert einbauen einbau liefern komplett fachgerecht
    gleichwertig gleichwertiger art angebotenes angebotene fabrikat typ hersteller
    bieters texterganzungen textergaenzungen material lohn einschl einschliesslich
    inkl inklusive bestehend bestellnummer best nr artikel art position pos stk
    stueck farbe mm cm
    """.split()
)


# Method 2 production choice, from experiments/method2_rerank.py (hold-out, n=200):
# claude-haiku-5-5 without few-shot scored best (0.575 acc@1, $0.11 / 200 requests);
# claude-opus-5-5 on the same 200 rows: 0.600 (+2.5 pts, within noise) at ~35x the cost.
RERANK_MODEL: str = "claude-haiku-5-5"
# Used only when no Anthropic key is configured but an OpenAI key is (e.g. the challenge's
# provided OPENAI_API_KEY). Not benchmarked here: the provided key had no remaining credit.
RERANK_MODEL_OPENAI: str = "gpt-4.1-mini"
RERANK_TOP_K: int = 20
RERANK_FEW_SHOT: int = 0  # few-shot examples did not help (0.560 with 3 vs 0.575 without)


# Method 3 (experiments/method3_agent.py): agent model and cascade threshold.
# Sonnet 5.5 as agent on 20 escalated rows: 0.35 vs Haiku 0.40 at ~20x the cost -> Haiku.
AGENT_MODEL: str = "claude-haiku-5-5"
AGENT_MAX_TURNS: int = 6
CASCADE_THRESHOLD: float = 0.8  # method 2 confidence below this escalates to the agent


@dataclass(frozen=True)
class HybridWeights:
    """Linear fusion weights for the per-signal scores of :class:`HybridMatcher`.

    Each signal is scaled to [0, 1] per query before fusion, so weights are
    directly comparable. Defaults are overwritten by CV tuning in experiments.
    """

    bm25: float = 1.0
    char_tfidf: float = 1.0
    headline: float = 0.5
    history: float = 1.5
    code: float = 2.0
    dimensions: float = 0.5
    prior: float = 0.1

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class RetrievalConfig:
    """Hyper-parameters of the individual retrievers."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    char_ngram_range: tuple[int, int] = (3, 5)
    history_top_k: int = 5  # neighbours aggregated by the history retriever
    candidate_k: int = 20  # candidates passed on to rerankers (methods 2/3)
    weights: HybridWeights = field(default_factory=HybridWeights)
