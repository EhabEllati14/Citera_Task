"""Method 2 experiments: LLM listwise reranking on top of method 1.

Run from the project root (needs OPENAI_API_KEY in .env):
    python -m experiments.method2_rerank

Same fixed hold-out as method 1 (fit on train, score the 200 test rows once).
LLM answers are cached on disk, so re-running is free and reproducible.
"""

from __future__ import annotations

import os
import time

import pandas as pd

from src.config import RESULTS_DIR
from src.evaluate import holdout_split, ranking_metrics
from src.llm import make_llm_client
from src.load_data import load_products, load_requirements
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher

TOP_K = 20
MAX_FALLBACK_RATE = 0.05  # more failures than this means the run is not a valid LLM evaluation
PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
# Models compared (comma-separated); the first one also gets the few-shot ablation.
# Default is the cheap production model only; expensive models must be requested explicitly
# (e.g. RERANK_MODELS=claude-haiku-5-5,claude-opus-5-5) so a re-run never spends money by surprise.
_DEFAULT_MODELS = "claude-haiku-5-5" if PROVIDER == "anthropic" else "gpt-4.1-mini"
MODELS = [m.strip() for m in os.getenv("RERANK_MODELS", _DEFAULT_MODELS).split(",") if m.strip()]
# Published list prices, USD per 1M tokens (input, output). Unknown models: cost not reported.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


def main() -> None:
    products, requirements = load_products(), load_requirements()
    train, test = holdout_split(requirements)
    targets = test["product_id"]
    queries = test.drop(columns="product_id")

    retriever = LearnedFusionMatcher().fit(products, train)  # shared stage 1 (fit once)
    rows: dict[str, dict] = {}
    stage1 = retriever.rank(queries, k=TOP_K)
    rows["method 1 (retrieval only)"] = ranking_metrics([[c.product_id for c in r] for r in stage1], targets)

    # First variant = production config (its decisions are saved for error analysis).
    variants = [(f"method 2: rerank top-20, no few-shot [{m}]", m, 0) for m in MODELS]
    variants.insert(1, (f"method 2: rerank top-20 + 3 few-shot [{MODELS[0]}]", MODELS[0], 3))
    decisions_out = None
    for label, model, n_examples in variants:
        llm = make_llm_client(PROVIDER, model)
        matcher = LLMRerankMatcher(llm, retriever=retriever, top_k=TOP_K, n_examples=n_examples)
        matcher.fit(products, refit_retriever=False)
        start = time.perf_counter()
        ranked = matcher.rank(queries, k=TOP_K)
        elapsed = time.perf_counter() - start
        metrics = ranking_metrics([[c.product_id for c in r] for r in ranked], targets)
        u = llm.usage
        price_in, price_out = PRICES.get(model, (float("nan"), float("nan")))
        cost = (u.prompt_tokens * price_in + u.completion_tokens * price_out) / 1e6
        metrics.update(
            fallback_rate=sum(d.fallback for d in matcher.last_decisions) / len(test),
            api_calls=u.calls - u.cache_hits,
            tokens_per_req=round((u.prompt_tokens + u.completion_tokens) / max(u.calls - u.cache_hits, 1)),
            cost_usd=round(cost, 4),
            sec_per_req=round(elapsed / len(test), 3),
        )
        if metrics["fallback_rate"] > MAX_FALLBACK_RATE:
            raise RuntimeError(
                f"{label}: {metrics['fallback_rate']:.0%} of LLM calls failed (see warnings: quota, auth, "
                "network). Refusing to report results that would silently equal method 1."
            )
        rows[label] = metrics
        if decisions_out is None:
            decisions_out = test.assign(
                stage1_top1=[r[0].product_id for r in stage1],
                pred=[d.product_id for d in matcher.last_decisions],
                confidence=[d.confidence for d in matcher.last_decisions],
                reason=[d.reason for d in matcher.last_decisions],
                in_top20=[t in {c.product_id for c in r} for t, r in zip(targets, stage1)],
            )

    table = pd.DataFrame(rows).T
    pd.set_option("display.width", 220)
    print(f"Held-out test results (n={len(test)}):\n")
    print(table.round(3).to_string())

    d = decisions_out
    fixed = ((d.pred == d.product_id) & (d.stage1_top1 != d.product_id)).sum()
    broken = ((d.pred != d.product_id) & (d.stage1_top1 == d.product_id)).sum()
    reachable = d.in_top20.sum()
    reachable_acc = (d.pred == d.product_id)[d.in_top20].mean()
    print(
        f"\nrerank vs stage 1: fixed {fixed}, broke {broken}; "
        f"accuracy among rows whose answer is in the top-20: {reachable_acc:.3f} (n={reachable})"
    )
    high = d.confidence >= 0.8
    print(
        f"confidence >= 0.8: {high.mean():.1%} of rows, accuracy {(d.pred == d.product_id)[high].mean():.3f}; "
        f"below: accuracy {(d.pred == d.product_id)[~high].mean():.3f}"
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "method2_results.csv")
    d.to_csv(RESULTS_DIR / "method2_decisions.csv", index=False)


if __name__ == "__main__":
    main()
