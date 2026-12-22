# Product Matching for Tender Requirements — Technical and Business Report

**Author:** Ehab Ellati · **Challenge:** Citera, LLM / AI Engineer · **Date:** 22 December 2026

---

## 1. Executive summary

A sanitary-ware manufacturer answers construction tenders by hand: someone reads each German
requirement and looks up the matching product among 2,180 catalog items. I built and compared three
ways to automate that lookup, each one adding a layer on top of the previous one:

1. **Hybrid retrieval with learned fusion** — seven complementary search signals combined by a
   small gradient-boosted ranker. No LLM, no running cost. **52.0 % top-1.**
2. **LLM reranker** — an LLM reads the requirement and the top 20 candidates from method 1 and picks
   one. **57.5 % top-1** for about $0.0006 per requirement with Claude Haiku 5.5 (60.0 % with
   Claude Opus 5.5, at 35 times the cost).
3. **Agentic retrieval** — an LLM agent with catalog tools that can look beyond the shortlist, used
   as a fallback for uncertain cases. **57.0 % top-1**, no gain over method 2.

The most important result is about the data rather than the models: identical requirement texts
were historically answered with different products in 82 cases, which caps any method at **89.8 %**
on this data; on our test set 32 of 200 rows contradict an identical training example, which caps
a method that learns from history realistically near 84 % there (the strict oracle bound on the
test set is 97.5 %, because only 5 test rows conflict with each other). On the 168 answerable test rows, method 2 is right 64.3 % of the time. The remaining
errors are mostly vendor-neutral texts that never name a product series; the decision depended on
project context that the data does not contain. A larger model did not help on those cases.

**Recommendation:** deploy method 2. It is the most accurate per dollar, it explains each decision,
and its confidence score is calibrated — at confidence ≥ 0.8 (half of all requests) it is right
85.7 % of the time, so those can be answered automatically while the rest go to a specialist with a
ranked shortlist. It falls back to method 1 automatically if the API is unavailable. The next real
improvement will come from adding project context to the data, not from a different model.

## 2. Problem and constraints

Each requirement has a short headline and an optional longer description. The output is a single
`product_id`. The provided deliverable signature is `predict_product_id(df) -> list[str]`, and the
provided metric is exact-match accuracy. Constraints I designed for:

- **Three-hour budget**, so methods had to be cheap to iterate on and simple to explain.
- **German domain text** with compounds (*Tiefspülklosett*), abbreviations in the catalog
  (*HWB*, *ÜL*, *HLB*), umlaut variants and tender boilerplate (*liefern und montieren*).
- **New products appear**: 158 of the 318 products in the labels occur only once, so a pure
  classifier trained on past answers cannot be the whole solution.
- **Production realism**: per-request cost, latency, failure behaviour and explainability matter as
  much as accuracy for a team that answers tenders under deadline.

## 3. The data

Reproducible with `python -m experiments.data_analysis` (output in `results/data_analysis.txt`).

| Observation | Consequence for the design |
|---|---|
| 2,180 products, 12 categories, 68 % ceramics | catalog is small enough to score exhaustively |
| IDs with leading zeros and letters (`0014220000`, `45620900A1`) | IDs are always read as text — the default CSV reader would corrupt them |
| 23.6 % of requirements contain the exact product ID | an order-number signal is cheap and very strong |
| Partial and dotted IDs (`Artikel: 045450`, `0454.50.00`) | prefix and dot-tolerant code matching |
| Some texts cite several IDs (main product plus seat, fixing set) | "first ID wins" is wrong ~17 % of the time; the headline decides what the main item is |
| 328 products share their description with another product | colour/finish variants differ only in name and ID suffix |
| 3,089 non-breaking spaces, 27 missing details, 1 missing headline | NaN-safe, Unicode-normalised text handling |
| **82 groups of identical texts with different labels** | hard accuracy ceiling of 0.898 |

I deliberately never modify the raw CSVs. All cleaning happens in code at prediction time, so a new
requirement goes through exactly the same steps as the training data.

## 4. How I evaluated

A fair comparison was the first thing I built, before any model:

- **One fixed hold-out** of 200 requirements (random, `seed=42`), shared by all three methods.
  Not stratified on purpose: in reality many requests target products that were never seen before,
  and 21.5 % of the test rows are exactly that.
- **No leakage.** Anything that learns from past answers (nearest past requirements, popularity,
  the learned ranker, weight tuning) is fit on the 800 training rows only, and the learned ranker's
  own training data is produced out-of-fold. Without this, a test requirement would simply find its
  own label in the history and the accuracy would be inflated.
  Measured: the provided `evaluate_product_prediction` on the full file gives 0.803 for the
  production method 1 against 0.520 held-out, a 28-point gap that is entirely memorisation.
- **Metrics:** top-1 accuracy (the task metric), recall@k (is the right product in the top k — the
  upper bound for anything that reranks those k), MRR, plus cost and latency per request.
- **Robustness:** a 5-fold cross-validation over all 1,000 rows for method 1, because 200 test rows
  carry roughly ±3.5 points of noise. I treat differences smaller than that as ties.
- **Units:** accuracy is reported as a fraction (0.575 = 57.5 %). The provided `evaluate.py`
  docstring says "percentage" but the function returns a fraction; I kept the provided code as is.
- **Regression gate:** a test in CI fits method 1 on the training split and fails the build if
  held-out accuracy drops below 45 %, measured with the provided, unmodified evaluator.

## 5. Method 1 — Hybrid retrieval with learned fusion

**Why this design.** No single kind of search works for this data. Keyword search is precise on
series names and order numbers but misses paraphrases; character n-grams handle German compounds and
typos but are noisy; past requirements are the strongest hint for repeat products but useless for
new ones. Each signal fails in different places, so I combine them.

| Signal | What it captures |
|---|---|
| BM25 over words | exact terms: series, *rimless*, *Tiefspüler* |
| Character 3–5-gram TF-IDF | compounds, inflection, typos, abbreviations |
| Headline vs. product name | which product is the main one when several are cited |
| Nearest past requirements | tenders repeat; a similar past request → same product |
| Order numbers in the text | exact (1.0) and prefix (1/n) matches |
| Millimetre dimensions | `600x460`, `B/T 500/470` |
| Popularity prior | breaks ties between near-identical variants |

Each signal is a small class behind one interface (`fit`, `score`), so a signal can be added,
removed or swapped without touching anything else — that is how the ablation was done. All scoring
is vectorised with sparse matrices.

**Combining the signals.** First a weighted sum with weights tuned by cross-validation on the
training rows; then a gradient-boosted classifier that re-scores the top 50 candidates from 25
features (each signal's score, rank and gap to the best). The learned version can express rules a
weighted sum cannot, such as "trust the cited order number unless the headline says *WC-Sitz* and
the number belongs to a toilet".

**Partial coverage and how it extends.** The brief allows a method that only works for a subset of
products. Method 1 covers the whole catalog by construction: the catalog signals score every
product, including the 158 that appear only once in the labels and products never ordered before
(34.9 % top-1 on test rows whose product is absent from the training history, 56.7 % when it is
present). New products are covered the moment they are added to `products.csv`, and every new
labelled answer improves the history signal immediately, without retraining.

**Results.** 52.0 % top-1 and 84 % recall@20, against 17.5 % for keyword search alone. Removing the
order-number signal costs 11 points, removing past requirements 4, every other signal 1–2. In
cross-validation the learned fusion ties the weighted sum on top-1 but lifts recall@20 from 81 % to
84 %, which is exactly what method 2 needs, so it became the candidate generator.

## 6. Method 2 — LLM listwise reranker

**Why.** Method 1 almost always finds the right family of products but often picks the wrong
member: the wrong size, the wrong series, *with* instead of *without* soft-close, or the toilet whose
number was cited in a seat requirement. Those are reading-comprehension decisions, which is where an
LLM adds value. Asking the LLM to choose among 20 real candidates — instead of generating an answer —
keeps it grounded in the catalog.

**Design decisions.**

- All 20 candidates in one prompt, so the model compares near-identical variants side by side and
  each requirement costs one call.
- Candidates are numbered and the model returns a number, so it cannot invent a product ID. The
  answer format is enforced by the API (structured JSON output).
- Every failure — network, quota, malformed answer — falls back to the method 1 answer, so the
  system can never be worse than method 1 because of the LLM.
- An LLM interface with two implementations (Claude, OpenAI). This mattered in practice: the OpenAI
  key provided with the challenge had no remaining credit, and switching providers was a
  configuration change, not a rewrite.
- A disk cache keyed on the full request, so every experiment is reproducible and re-runs are free.

**Choosing the model and prompt by measurement.**

| Variant (200 test rows unless noted) | Top-1 | Cost / 200 |
|---|---|---|
| Claude Haiku 5.5, no examples | **57.5 %** | $0.11 |
| Claude Haiku 5.5, with 3 similar past requirements as examples | 56.5 % | $0.12 |
| Claude Opus 5.5, no examples | 60.0 % | ≈ $4.06 |

Opus is 2.5 points better than Haiku on the same 200 rows. That is inside the ±3.5-point noise of
this test set, and it costs about 35 times more ($203 instead of $5.50 per 10,000 requirements). I
chose Haiku without examples as the production setting (`src/config.py`); Opus remains the upgrade
path if the business decides those 2.5 points are worth the price.

**What the numbers say.** +5.5 points over method 1 (32 decisions fixed, 21 broken). When the right
product is in the 20 candidates, the LLM picks it 68.5 % of the time; for the other 16 % of requests
the right product never reaches it. The confidence it reports is meaningful: ≥ 0.8 on 52.5 % of rows
with 85.7 % accuracy.

## 7. Method 3 — Agentic retrieval

**Why.** Methods 1 and 2 can only choose from the retrieved list. An agent can reformulate the
search, filter by exact keywords (`["vero", "1200"]`), inspect products and decide when it has
enough evidence — the natural next step when the shortlist is the bottleneck.

**Design decisions.**

- Four tools: catalog search, keyword filter, product lookup, and `submit_answer`, whose product ID
  is checked against the catalog (an unknown ID is returned to the model as an error to correct).
- I wrote the tool loop myself instead of using the SDK's runner, to keep explicit control: at
  most six model calls per requirement, an instruction to submit on the last turn, strict tool
  schemas, and the same fallback-on-failure rule as method 2.
- **Cascade** for production: method 2 answers first; only requirements with confidence below 0.8
  (47.5 %) are escalated, together with method 2's pick as a hint. Agent cost is spent only where
  method 2 is unreliable.

**Results — an honest negative.** Agent alone 57.0 %, cascade 57.0 %, versus 57.5 % for method 2.
The agent does what it was built for — it solved 2 of the 32 requirements whose product was outside
the top 20 — but overall it fixed 7 answers and broke 8. A stronger agent model (Claude Sonnet 5.5)
on 20 of the hard rows scored 35 % against Haiku's 40 % at twenty times the cost.

Reading the failures explains it. Most are texts like *"Waschtisch Sanitärporzellan"* or
*"Handwaschbecken wandhängend"* that name no series: whether D-Code, Starck 3 or DuraStyle was
delivered was decided by the project, not the text. Others are inconsistent labels, such as a
shower-tray requirement labelled with a sound-insulation set. More search or a bigger model cannot
recover information the input does not contain, which is exactly what the data analysis in
section 3 predicts.

## 8. Comparison and business recommendation

| | Method 1 | **Method 2** | Method 3 (cascade) |
|---|---|---|---|
| Top-1 accuracy | 52.0 % | **57.5 %** | 57.0 % |
| Right product in top 5 | 73.0 % | 78.0 % | 79.0 % |
| Cost per 10,000 requirements | $0 | **≈ $5.50** | ≈ $12.50 |
| Latency per requirement | ~3 ms | ~0.3 s | ~0.3–0.8 s |
| Explains its decision | signal scores | one-line reason | full tool trace |
| Works offline | yes | falls back to method 1 | falls back to method 1 |

**Deploy method 2**, with this operating model (the deployed code selects Claude or OpenAI from
the configured key and serves method 1 when neither is available):

- **Auto-answer** requirements with confidence ≥ 0.8 — about half of the volume at ~86 % accuracy.
- **Assisted review** for the rest: the specialist sees the reranker's pick, its reason and method
  1's top 5 (right product included 78 % of the time), instead of searching 2,180 items.
- **Every correction becomes history.** The nearest-past-requirement signal uses new labelled
  examples immediately, without retraining.
- **Monitor** auto-accept accuracy on a weekly sample and the share of low-confidence requests; tune
  the 0.8 threshold to the business's tolerance for errors.

Method 1 remains the zero-cost fallback and the candidate generator. Method 3 is worth keeping for an
interactive assistant where a specialist asks follow-up questions, but not for batch matching.

### Approaches considered but not built

The brief asks to compare approaches, not to implement all of them. These are the alternatives I
weighed, and why each one did not make the cut for the three-hour budget.

| Approach | What it is | Why not built (or not alone) |
|---|---|---|
| Rules only | Regex on order numbers, series names, dimensions | Built as signals inside method 1. Alone it covers only texts that cite an order number |
| Supervised classifier over product IDs | Text in, one of ~1,000 classes out | 158 of 318 labelled products occur once and most catalog products never occur, so it cannot predict unseen products. The history kNN signal keeps its benefit without that limit |
| Dense multilingual embeddings (e.g. `bge-m3`, `multilingual-e5`) | Semantic similarity between text and catalog | Most promising untested addition: it would raise recall@20, the ceiling of the reranker. Blocked by a broken local PyTorch; the design takes it as one more retrieval signal |
| Cross-encoder reranker (e.g. `bge-reranker-v2-m3`) | A local model that scores each text-product pair | A free, local alternative to the LLM reranker; same PyTorch blocker. Worth a head-to-head against method 2 |
| Fine-tuned bi-encoder or LLM | Train on the 800 labelled pairs | Too little data for a reliable fine-tune in the time, and the label conflicts would be learned too |
| LLM over the whole catalog | Put all products in the prompt | Possible with long-context models, but slow and expensive per request, and harder to control than ranking a shortlist |
| Open-source LLM (e.g. Qwen via Ollama) | Same reranker, no API cost | No GPU on the development laptop; the provider interface would accept it unchanged |
| Project-level context | Use the other line items of the same tender | Likely the largest gain, but the data has no project identifier and the rows are shuffled |

## 9. How the work was done

**Plan first.** Before writing code I read the brief, the provided code and the data, profiled
the data, and agreed a plan: build the evaluation first, then three methods in increasing order of
cost and capability, each one usable as the fallback of the next.

**Git workflow.** The starter code was committed unchanged as the first commit on `main`. Each
method was then built on its own branch and merged through a pull request only after CI passed:

| PR | Branch | Content | Merged |
|---|---|---|---|
| #1 | `feature/method-1-hybrid-retrieval` | method 1, evaluation framework, tests, CI | 12:39 |
| #2 | `feature/method-2-llm-reranker` | method 2, LLM clients, model selection | 13:15 |
| #3 | `feature/method-3-agentic-retrieval` | method 3, cascade, default switched to method 2 | 13:29 |
| #4 | `docs/solution-overview` | README overview | 13:31 |
| #5 | `docs/data-analysis` | data analysis and accuracy ceiling | 13:35 |
| #6 | `chore/quality-and-docs` | lint gate, code-quality pass, this report | — |

**Continuous integration.** GitHub Actions runs on every pull request and push to `main`, on Python
3.11 and 3.12: ruff lint and format check, byte-compilation, and 27 tests:

- unit tests of preprocessing, every retriever's output contract and the metrics;
- contract tests of every matcher: same length and order as the input, valid IDs, empty input,
  missing columns, missing values, compatibility with the provided evaluator;
- LLM tests with a scripted fake model: valid answers, out-of-range and malformed answers, API
  outages, the agent's turn limit, rejection of invented IDs, and the cascade's routing;
- the real-data accuracy regression gate described in section 4.

No test needs an API key or the network, so CI is free, fast and deterministic.

**Secrets and cost control.** API keys exist only in a local `.env` file that git ignores; they are
never logged, cached or committed. Billing errors are detected and not retried, and the experiment
scripts refuse to report results if more than 5 % of LLM calls failed — otherwise an outage would
silently show the LLM methods equal to method 1. Total LLM spend for all experiments was about $5. One lesson is recorded in the code: the method 2
script once defaulted to also running Opus, so a supposedly cached re-run spent real money; the default is
now the cheap model only, and expensive models must be requested explicitly.

**AI assistance.** Citera's brief allows any tools, and I used **Claude Code** throughout as a pair
programmer: to plan the approach, write and refactor the code, run the experiments and review the
errors. Its Claude API skill was used to get the current Claude SDK usage right (structured output,
tool use, model identifiers). The decisions in this report — which signals to keep, which model to
deploy, when to stop spending on a stronger model, and the conclusion that the remaining errors are a
data problem — were made from the measurements shown, and every number can be reproduced from the
scripts in `experiments/`.

## 10. Risks and limitations

- **Small test set.** 200 rows means about ±3.5 points of noise; method 2's lead over method 3 is
  within that, its lead over method 1 is not, and neither is Opus's 2.5-point lead over Haiku.
  The Sonnet agent comparison used 20 rows.
- **Label quality.** The labels contain contradictions (section 3), so measured accuracy understates
  how often the system gives a defensible answer.
- **Vendor dependency.** Methods 2 and 3 depend on an external API; mitigated by the provider
  interface and the automatic fallback to method 1.
- **Dense embeddings were not tested.** The laptop's PyTorch installation was broken and I chose not
  to spend the time budget fixing the environment; the design accepts an embedding signal as one more
  retriever class.

## 11. Next steps, in order of expected value

1. **Add project context** — the other requirements of the same tender, or the customer's previous
   orders. Requirements of one project usually share a series, which addresses the largest error
   group directly. This needs a project identifier the current data does not have.
2. **Audit the contradictory labels** with a domain expert; it raises both the ceiling and the
   trustworthiness of the evaluation.
3. **Improve recall** so the right product reaches the reranker more often: multilingual dense
   embeddings or a bi-encoder fine-tuned on the labelled pairs, and query rewriting for very short
   headlines.
4. **Close the feedback loop** in production: log specialist corrections as new history and
   recalibrate the confidence threshold monthly.

## Appendix — Reproducing everything

```bash
pip install -r requirements.txt
cp .env.example .env                       # ANTHROPIC_API_KEY, only needed for methods 2-3
python -m unittest discover -s tests -t .
python -m experiments.data_analysis
python -m experiments.method1_hybrid
python -m experiments.method2_rerank       # served from .cache/ when available
python -m experiments.method3_agent
```

Detailed tables, ablations and per-row decisions: [RESULTS.md](../RESULTS.md) and `results/`.
