"""Method 3 experiments: agentic retrieval, standalone and as a confidence cascade.

Run from the project root (needs ANTHROPIC_API_KEY in .env):
    python -m experiments.method3_agent

Same fixed hold-out as methods 1-2. All LLM calls are cached on disk.
"""

from __future__ import annotations

import os
import time
from collections import Counter

import pandas as pd

from src.agent import AgentMatcher, CascadeMatcher, ClaudeAgentBackend
from src.config import RERANK_FEW_SHOT, RERANK_MODEL, RERANK_TOP_K, RESULTS_DIR
from src.evaluate import holdout_split, ranking_metrics
from src.llm import make_llm_client
from src.load_data import load_products, load_requirements
from src.matchers import LearnedFusionMatcher
from src.rerankers import LLMRerankMatcher

AGENT_MODEL = os.getenv("AGENT_MODEL", "claude-haiku-5-5")
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
THRESHOLD = 0.8
TOP_K = 20


def cost(usage, model: str) -> float:
    price_in, price_out = PRICES.get(model, (float("nan"), float("nan")))
    return (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1e6


def main() -> None:
    products, requirements = load_products(), load_requirements()
    train, test = holdout_split(requirements)
    targets, queries = test["product_id"], test.drop(columns="product_id")
    retriever = LearnedFusionMatcher().fit(products, train)
    stage1 = retriever.rank(queries, k=TOP_K)
    in_top20 = [t in {c.product_id for c in r} for t, r in zip(targets, stage1)]
    ids = lambda ranked: [[c.product_id for c in r] for r in ranked]  # noqa: E731
    rows: dict[str, dict] = {"method 1 (retrieval only)": ranking_metrics(ids(stage1), targets)}

    # Method 2 (production config, served from cache).
    reranker = LLMRerankMatcher(
        make_llm_client("anthropic", RERANK_MODEL), retriever=retriever, top_k=RERANK_TOP_K, n_examples=RERANK_FEW_SHOT
    ).fit(products, refit_retriever=False)
    m2 = reranker.rank(queries, k=TOP_K)
    m2_pred = [d.product_id for d in reranker.last_decisions]
    rows[f"method 2: rerank [{RERANK_MODEL}]"] = ranking_metrics(ids(m2), targets)

    # Method 3a: agent alone on every requirement.
    agent = AgentMatcher(ClaudeAgentBackend(model=AGENT_MODEL), retriever=retriever).fit(
        products, refit_retriever=False
    )
    start = time.perf_counter()
    m3a = agent.rank(queries, k=TOP_K)
    elapsed = time.perf_counter() - start
    traces = agent.last_traces
    metrics = ranking_metrics(ids(m3a), targets)
    metrics.update(
        fallback_rate=sum(t.decision.fallback for t in traces) / len(test),
        avg_turns=sum(t.turns for t in traces) / len(test),
        cost_usd=round(cost(agent.usage, AGENT_MODEL), 4),
        sec_per_req=round(elapsed / len(test), 2),
    )
    rows[f"method 3a: agent alone [{AGENT_MODEL}]"] = metrics

    # Method 3b: cascade — method 2, escalate confidence < THRESHOLD to the agent.
    cascade_agent = AgentMatcher(ClaudeAgentBackend(model=AGENT_MODEL), retriever=retriever).fit(
        products, refit_retriever=False
    )
    cascade = CascadeMatcher(reranker, cascade_agent, threshold=THRESHOLD)
    m3b = cascade.rank(queries, k=TOP_K)
    metrics = ranking_metrics(ids(m3b), targets)
    metrics.update(
        escalation_rate=sum(cascade.last_escalated) / len(test),
        cost_usd=round(cost(cascade_agent.usage, AGENT_MODEL), 4),  # agent part; method 2 part: $0.11
    )
    rows[f"method 3b: cascade m2 -> agent if conf<{THRESHOLD} (production)"] = metrics

    table = pd.DataFrame(rows).T
    pd.set_option("display.width", 230)
    print(f"Held-out test results (n={len(test)}):\n")
    print(table.round(3).to_string())

    # ---- Analysis ---------------------------------------------------------
    a_pred = [t.decision.product_id for t in traces]
    c_pred = [d.product_id for d in cascade.last_decisions]
    y = list(targets)
    outside = [i for i in range(len(y)) if not in_top20[i]]
    solved_agent = sum(a_pred[i] == y[i] for i in outside)
    solved_cascade = sum(c_pred[i] == y[i] for i in outside)
    print(f"\nrows whose answer is NOT in the top-20 (unreachable for methods 1-2): {len(outside)}")
    print(f"  agent alone solved {solved_agent}, cascade solved {solved_cascade}")
    for name, pred in (("agent alone", a_pred), ("cascade", c_pred)):
        fixed = sum(p == t and m != t for p, m, t in zip(pred, m2_pred, y))
        broke = sum(p != t and m == t for p, m, t in zip(pred, m2_pred, y))
        print(f"{name} vs method 2: fixed {fixed}, broke {broke}")
    esc = [i for i, e in enumerate(cascade.last_escalated) if e]
    print(
        f"escalated rows: method 2 accuracy {sum(m2_pred[i] == y[i] for i in esc) / max(len(esc), 1):.3f} -> "
        f"cascade {sum(c_pred[i] == y[i] for i in esc) / max(len(esc), 1):.3f} (n={len(esc)})"
    )
    tools = Counter(call.split("(")[0] for t in traces for call in t.tool_calls)
    print(f"agent tool usage: {dict(tools)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "method3_results.csv")
    test.assign(
        method2=m2_pred,
        agent=a_pred,
        cascade=c_pred,
        escalated=cascade.last_escalated,
        in_top20=in_top20,
        agent_turns=[t.turns for t in traces],
        agent_tools=[" ; ".join(t.tool_calls) for t in traces],
        agent_reason=[t.decision.reason for t in traces],
    ).to_csv(RESULTS_DIR / "method3_decisions.csv", index=False)


if __name__ == "__main__":
    main()
