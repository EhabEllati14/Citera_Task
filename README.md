# Matching tender requirements to Duravit products

A sanitary-ware manufacturer receives requirements from construction tenders, written in German,
often vendor-neutral ("Waschtisch aus Sanitärporzellan, 600 x 480 mm, oder gleichwertig"), and has
to answer each one with a product from a catalog of 2,180 items. This repository is my solution to
the Citera challenge (original brief in [docs/CHALLENGE.md](docs/CHALLENGE.md)): three matching
methods, each built on the previous one, all evaluated the same way on the same held-out data.

If you only read one more document, read **[docs/REPORT.md](docs/REPORT.md)** — the full write-up
of the problem, every decision and why it was made, results, business recommendation and next
steps. The raw numbers, ablations and per-method tables are in [RESULTS.md](RESULTS.md).

## Result in one table

All methods are fit on the same 800 labeled requirements and scored once on the same 200 held-out
requirements (`seed=42`).

| Method | Top-1 accuracy | Right product in top 5 | MRR | Cost per 200 requests |
|---|---|---|---|---|
| Keyword search (BM25 baseline) | 17.5 % | 41.5 % | 0.278 | $0 |
| **1 — Hybrid retrieval + learned fusion** | 52.0 % | 73.0 % | 0.613 | $0 |
| **2 — Method 1 + LLM reranker** (default) | **57.5 %** | 78.0 % | **0.665** | $0.11 |
| **3 — Agentic cascade** | 57.0 % | **79.0 %** | 0.661 | $0.25 |

Two findings matter more than the table itself:

- **The data has a ceiling.** In 82 groups of *identical* requirement texts the historical answer
  differs, so no method can exceed 89.8 % top-1 on this data. On the test set, 32 of 200 rows
  contradict an identical training row (the text cannot say which label is right), so a method
  that learns from history realistically tops out near 84 % there; on the 168 answerable rows
  method 2 reaches 64.3 %. The missing information is project context, not model capability — a
  stronger LLM (Claude Sonnet 5.5) did not do better than the small one on the hard cases.
- **The reranker's confidence is calibrated.** When method 2 says confidence ≥ 0.8 (about half of
  all requests) it is right 85.7 % of the time; below that, 26 %. In practice that means half the
  inbox can be answered automatically and the other half goes to a person, with a ranked shortlist.

Claude Opus 5.5 as the reranker reaches 60.0 %, within noise of Haiku's 57.5 % at 35 times the
cost. My recommendation is method 2 with Haiku in production, with method 1 as the free offline fallback (the code
falls back automatically when the API is unavailable).

## How it works

```mermaid
flowchart LR
    R[Requirement] --> P[Preprocessing<br/>umlauts, abbreviations,<br/>order numbers, mm sizes]
    P --> M1[Method 1<br/>7 retrieval signals<br/>+ learned fusion]
    M1 -->|top 20| M2[Method 2<br/>LLM picks one<br/>+ confidence]
    M2 -->|confidence ≥ 0.8| OUT[product_id]
    M2 -->|confidence < 0.8| M3[Method 3<br/>agent searches the<br/>catalog with tools]
    M3 --> OUT
    M1 -.->|no API / failure| OUT
```

**Method 1** combines seven signals that each catch something the others miss: BM25 and character
n-gram similarity over the catalog, a headline-to-product-name match, nearest past requirements
(tenders repeat), order numbers written in the text, millimetre dimensions and a popularity prior.
A gradient-boosted ranker learns how to weigh them. No LLM, about 3 ms per requirement.

**Method 2** gives the top 20 candidates from method 1 to an LLM (Claude Haiku 5.5), which reads the
German text and picks one, with a confidence and a short reason. Candidates are referenced by
number, so the model cannot invent a product id.

**Method 3** is an agent that is not limited to the shortlist: it can search the catalog with its
own query, filter by exact keywords, look products up and then submit an answer that is validated
against the catalog. In production it only handles the requirements method 2 is unsure about.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env                      # ANTHROPIC_API_KEY or OPENAI_API_KEY (optional, see below)

python -m unittest discover -s tests -t . # 27 tests, no API key needed
python -m experiments.data_analysis       # data profile and the accuracy ceiling
python -m experiments.method1_hybrid      # ~2 min on a laptop CPU
python -m experiments.method2_rerank      # LLM answers are cached in .cache/, re-runs cost $0
python -m experiments.method3_agent
```

```python
from src.tasks import predict_product_id           # method 2, the default
from src.tasks import predict_product_id_hybrid    # method 1
from src.tasks import predict_product_id_agentic   # method 3

predict_product_id(df)   # df with "requirement" and "requirement_detail" -> list of product_ids, same order
```

The default `predict_product_id` picks its LLM from the keys it finds: Claude if
`ANTHROPIC_API_KEY` is set (the benchmarked setup), otherwise OpenAI if `OPENAI_API_KEY` is set
(`gpt-4.1-mini`, not benchmarked because the provided key had no credit), otherwise it serves
method 1 directly without attempting any API call. Accuracy figures are fractions in this
repository (0.575 = 57.5 %); note that the provided `evaluate.py` docstring calls its return
value a percentage, but it returns a fraction.

### Running the provided evaluator

`evaluate_product_prediction(load_requirements(), predict_product_id_hybrid)` returns **0.803**.
That number is in-sample: the production model is fitted on all 1,000 labelled rows, so each
requirement finds its own answer in the history signal. The honest figure is the held-out one,
**0.520** for method 1 and **0.575** for method 2 (`experiments/method1_hybrid.py`,
`experiments/method2_rerank.py`), where the history only contains training rows. Running the
default `predict_product_id` (method 2) on the full file makes about 1,000 LLM calls (roughly
$0.55 on `claude-haiku-5-5`); only the 200 hold-out rows are cached.

## Repository layout

| Path | What is in it |
|---|---|
| `src/preprocessing.py` | text normalisation, abbreviation expansion, order-number and dimension extraction |
| `src/retrieval.py` | the seven retrieval signals, one class each behind a common interface |
| `src/matchers.py` | `ProductMatcher` interface, hybrid and learned-fusion matchers (method 1) |
| `src/llm.py`, `src/llm_anthropic.py` | provider-independent LLM client (Claude and OpenAI), JSON output, cache, cost tracking |
| `src/rerankers.py` | LLM reranker (method 2) |
| `src/agent.py` | tool-using agent and confidence cascade (method 3) |
| `src/tasks.py` | the deliverable `predict_product_id` functions |
| `src/evaluate.py` | the provided accuracy metric, plus recall@k, MRR and the shared splits |
| `src/config.py` | every tunable value and production setting in one place |
| `experiments/` | one reproducible script per method, plus the data analysis |
| `results/` | metrics, per-requirement decisions, error lists and run logs |
| `tests/` | unit, contract and accuracy-regression tests |
| `docs/` | the report and the original challenge brief |

## How the work was organised

Every method was developed on its own branch and merged through a pull request only after GitHub
Actions passed: lint and format check (ruff), compilation, and the full test suite on Python 3.11
and 3.12, including an accuracy gate that fails if method 1 drops below 45 % on the held-out data.
The history on `main` reads as the project did: starter code, then method 1, 2 and 3, then
documentation. Details, the timeline and how AI assistance was used are in
[docs/REPORT.md](docs/REPORT.md#9-how-the-work-was-done).

API keys live only in a local `.env` file that git ignores; the test suite and CI never need a key
because the LLM is replaced by a scripted fake in tests.
