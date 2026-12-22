# Product Matching — Solution & Results

## Data analysis (task 1)

Reproduce: `python -m experiments.data_analysis` → `results/data_analysis.txt`. The raw CSVs are
never modified: all cleaning happens in code (`src/preprocessing.py`), so exactly the same
transformations apply to new, unseen requirements at prediction time.

| Finding | Number | Handling |
|---|---|---|
| Catalog / requirements / distinct targets | 2 180 / 1 000 / 318 | — |
| Targets seen only once | 158 | catalog retrievers generalise to unseen products |
| product_id with leading zeros / letters (`0014220000`, `45620900A1`) | lengths 10-15 | ids always read as text |
| Products with an identical description to another one (variants) | 328 | name + id suffix kept; prior breaks ties |
| Missing `requirement` / `requirement_detail` | 1 / 27 | NaN-safe text assembly |
| Non-breaking spaces, umlauts, catalog abbreviations (HWB, ÜL, HLB) | 3 089 nbsp | NFKC, umlaut folding, abbreviation expansion |
| Exact target id written in the text | 23.6 % | exact / prefix / dotted code matching |
| Texts citing several catalog ids (main item + accessories) | 16 | headline signal + learned fusion decide |
| **Groups of identical texts with conflicting labels** | **82 groups, 192 rows** | see ceiling below |

**Accuracy ceiling.** Identical requirement texts are labeled with different products in 82 of
131 duplicate groups. A deterministic matcher gives one answer per text, so **no method can exceed
0.898 acc@1 on this data**. On the hold-out it is sharper: 56 of 200 test rows have an identical text
in the training data, and for **32 of them (16 % of the test set) the training label is a different
product**. The labels reflect project context (which series a tender used) that is not in the text.
This explains the plateau of methods 2-3 and motivates the data-side next steps.

| Hold-out split | rows | method 1 | method 2 | method 3 (cascade) |
|---|---|---|---|---|
| all test rows | 200 | 0.520 | 0.575 | 0.570 |
| answerable (no contradicting identical training row) | 168 | 0.595 | 0.643 | 0.631 |
| contradicted by an identical training row | 32 | 0.125 | 0.219 | 0.250 |

Realistic best on this test set for a method that learns from history: 0.840 (every answerable row
right, every contradicted row wrong). The strict oracle bound is 0.975: only 5 test rows conflict
with an identical *test* row, and a model could in principle guess the minority label on the 32
contradicted rows, though the text carries no signal for it. Reusing the most frequent historical label for texts
seen verbatim lowers method 2 from 0.575 to 0.555, because those historical labels disagree.

## Evaluation protocol (shared by all methods)

- **Fixed hold-out**: 80 % train (800) / 20 % test (200), `seed=42` (`src/evaluate.py::holdout_split`).
  Every method is scored on the *same* 200 rows. 21.5 % of test rows target a product that never
  occurs in the training history — a realistic share of "new" products.
- **No leakage**: history-based components (kNN over past requirements, popularity prior) are fit on
  training rows only. Weight tuning and the learned ranker use inner 5-fold CV on the training part.
- **Robustness check**: 5-fold CV over all 1 000 labeled rows (mean ± std), because n=200 has a
  standard error of about ±3.5 accuracy points.
- **Metrics**: `accuracy@1` (the task metric), `recall@k` (is the true product in the top k? — the
  ceiling for any reranker), `MRR`.

Reproduce: `python -m experiments.method1_hybrid` (≈2 min, CPU only) · tests: `python -m unittest discover -s tests -t .`

## Method 1 — Hybrid retrieval with learned fusion (no LLM)

**Idea.** No single signal is sufficient, but they fail in different places, so they are fused:

| Signal (`src/retrieval.py`) | Captures |
|---|---|
| `bm25` — Okapi BM25 over word tokens (sparse, vectorised) | exact terms: series names, "rimless", "Tiefspüler" |
| `char_tfidf` — char 3–5-gram TF-IDF | German compounds, typos, inflection, abbreviations |
| `headline` — short `requirement` vs. product *name* | which product is the main one when the text cites several |
| `history` — kNN over past labeled requirements | tenders repeat; similar past request → same product |
| `code` — exact / prefix match of order numbers | `#2527090000`, `Artikel: 045450` (prefix), dotted numbers |
| `dimensions` — overlap of 3–4-digit mm values | `600x460`, `B/T 500/470` |
| `prior` — log popularity in the history | breaks ties between near-identical variants |

Domain preprocessing (`src/preprocessing.py`): umlaut folding, non-breaking spaces, catalog
abbreviation expansion (`HWB → handwaschbecken`, `ÜL → ueberlauf`, ...), tender-boilerplate stopwords.

**Fusion.** (a) linear weighted sum, weights tuned by CV coordinate ascent; (b) **learning-to-rank**:
the linear hybrid proposes 50 candidates, a gradient-boosted classifier rescores them from 25
features (each signal's score, rank and gap to the best). Training rows are generated out-of-fold.

### Results (hold-out test, n = 200)

| Variant | acc@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|
| only BM25 (classic lexical search) | 0.175 | 0.415 | 0.615 | 0.278 |
| only char TF-IDF | 0.285 | 0.495 | 0.660 | 0.376 |
| only history kNN | 0.265 | 0.490 | 0.490 | 0.357 |
| rule: mentioned order number, else BM25 | 0.345 | 0.540 | 0.665 | 0.428 |
| hybrid, linear fusion | 0.500 | 0.680 | 0.810 | 0.580 |
| **hybrid + learned fusion (final method 1)** | **0.520** | **0.730** | **0.840** | **0.613** |

5-fold CV over all data: linear 0.471 ± 0.045 acc@1 / 0.809 recall@20; learned fusion
0.464 ± 0.038 acc@1 / **0.841 ± 0.017 recall@20**, MRR 0.575.

**Ablation** (remove one signal from the tuned linear model): `code` −11 pts, `history` −4 pts,
`bm25` / `char_tfidf` −1–2 pts each. Every signal contributes.

**Seen vs. unseen products** (final model): 0.567 acc@1 when the product occurs in history, 0.349 when
it does not — the catalog retrievers still generalise to new products.

### Interpretation

- Fusion roughly **triples** classic lexical search (0.175 → 0.52).
- Learned fusion's top-1 gain is within noise, but it reliably lifts **recall@20 to 84 %**, which is the
  ceiling for the reranker of method 2 — the reason it is the chosen candidate generator.
- Error analysis (`results/method1_errors.csv`, 96 errors): only 4 are pure colour/finish duplicates;
  most are wrong *size / series / accessory-vs-main-product* decisions (e.g. a WC-seat requirement
  that also cites the toilet's order number) and some apparent label noise (bathtub requirement
  labeled with a bathtub anchor). Those decisions need reading comprehension → method 2.

**Pros:** free, deterministic, explainable per signal, ~3 ms/requirement, no external API, works
without history (degrades gracefully). **Cons:** no semantic understanding of negations
("ohne Absenkautomatik") or of which cited product is the main one; ceiling bounded by recall.

**Not done / next steps:** dense multilingual embeddings as an extra signal (blocked locally by a
broken PyTorch install; pluggable as one more `Retriever`), fine-tuned bi-encoder on the labeled pairs.

## Method 2 — Hybrid retrieval + LLM listwise reranker

**Idea.** Method 1 reliably finds the right product *family* (recall@20 = 84 %) but its top-1 choice
misses size, series, option and "main product vs. cited accessory" decisions. An LLM reads the
requirement and the top-20 candidates (name + description, referenced by index so ids cannot be
hallucinated) and returns `{choice, confidence, reason}`. Any API/parsing failure falls back to the
method 1 top-1, so the system never degrades below method 1.

**Engineering.** Provider-agnostic `LLMClient` interface (Claude and OpenAI implementations),
schema-enforced JSON (Claude structured outputs), SDK retries, billing errors fail fast, content-
addressed disk cache (re-runs are free and reproducible), concurrent calls, token/cost accounting.
The experiment refuses to report a run in which more than 5 % of calls failed.

### Results (same hold-out, n = 200)

| Variant | acc@1 | recall@5 | MRR | cost / 200 req | latency |
|---|---|---|---|---|---|
| method 1 (retrieval only) | 0.520 | 0.730 | 0.613 | $0 | ~3 ms |
| **method 2, claude-haiku-5-5, no few-shot (production)** | **0.575** | **0.780** | **0.665** | **$0.11** | 0.3 s |
| method 2, claude-haiku-5-5, + 3 few-shot past requirements | 0.565 | 0.765 | 0.650 | $0.12 | 0.3 s |

| method 2, claude-opus-5-5, no few-shot | 0.600 | 0.770 | 0.676 | ≈ $4.06 | 0.4 s |

Model choice (`results/method2_model_comparison.csv`): Opus 5.5 is +2.5 points over Haiku 5.5 on
the same 200 rows — inside the ±3.5-point noise of this test set — at ~35x the cost ($203 vs. $5.50
per 10,000 requests). **Haiku chosen**; Opus is the option if accuracy is worth that price.

**Analysis.**
- +5.5 pts acc@1 over method 1; the reranker fixed 32 and broke 21 decisions.
- Ceiling: the right product is in the candidate list for 168/200 rows; among those the LLM picks
  it 68.5 % of the time. Remaining headroom is split between recall (stage 1) and choice (stage 2).
- **Calibrated confidence**: confidence ≥ 0.8 on 52.5 % of rows with 85.7 % accuracy, vs. 26 %
  below. Business use: auto-accept confident matches, route the rest to a human reviewer.
- Few-shot past requirements did not help (within noise) and cost more tokens → disabled.

**Pros:** biggest accuracy gain per dollar, explainable (a reason per decision), robust fallback,
calibrated confidence. **Cons:** API dependency and latency (0.3 s vs. 3 ms), small per-request
cost, bounded by stage-1 recall.

## Method 3 — Agentic retrieval (tool-using LLM) and confidence cascade

**Idea.** Methods 1-2 can only choose among the retrieved top-20; for 32/200 test rows (16 %) the
right product is not in that list. The agent is not bound to a fixed list: seeded with the method 1
shortlist, it can `search_catalog` (its own reformulated query), `filter_catalog` (exact keywords,
e.g. `["vero", "1200"]`), `get_product`, and must `submit_answer` with an id that exists in the
catalog (unknown ids are rejected and the model retries).

**Production pattern — cascade.** Method 2 answers; only requirements with confidence < 0.8
(47.5 %) are escalated to the agent, with the first-pass pick as a hint. Agent tokens are spent
exactly where method 2 is unreliable (26 % accuracy on those rows).

**Safety & cost controls.** Hand-written tool loop (explicit control the SDK runner does not give):
hard cap of 6 turns, "submit now" instruction on the last turn, prompt budget of 4 tool calls,
strict tool schemas, catalog validation of the answer, fallback to the previous stage on any API
failure / text-only answer / exhausted turns, disk cache, cost accounting, injectable backend
(scripted fake in tests).

### Results (same hold-out, n = 200, agent = claude-haiku-5-5)

| Variant | acc@1 | recall@5 | MRR | cost / 200 req | notes |
|---|---|---|---|---|---|
| method 2 (reference) | 0.575 | 0.780 | 0.665 | $0.11 | |
| method 3a: agent alone | 0.570 | 0.770 | 0.659 | $0.21 | 1.84 turns avg, 0.8 s/req, 0 % fallbacks |
| method 3b: cascade (m2 → agent if conf < 0.8) | 0.570 | 0.790 | 0.661 | $0.11 + $0.14 | 47.5 % escalated |

Tool usage over 200 runs: `get_product` 142, `search_catalog` 89, `filter_catalog` 54.
Stronger agent model: claude-sonnet-5-5 on 20 escalated rows scored 0.35 vs. 0.40 for Haiku
(method 2: 0.30) at ~20x the cost → not adopted.

**Analysis — an honest negative result.** The agent works as designed (it solved 2 of the 32
requirements unreachable by methods 1-2) but does not beat method 2 overall (fixed 7, broke 8).
Inspecting the escalated errors shows why: most are **vendor-neutral tender texts** ("Waschtisch
Sanitärporzellan", "Handwaschbecken wandhängend", "oder gleichwertig") that name no series, so
whether D-Code, Starck 3 or DuraStyle was chosen depends on project context that is not in the
text; others are label inconsistencies (e.g. "Duschwanne Starck Slimline 1600x750" labeled with a
sound-insulation set). More model capability or more search cannot recover information the input
does not contain — the ceiling is the data, not the model.

**Pros:** can leave the retrieved list, explainable traces (every tool call logged), handles
vague requests interactively. **Cons:** ~2x tokens and ~3x latency of method 2, no accuracy gain
on this data.

---

## Final comparison and recommendation

| Method | acc@1 | recall@5 | MRR | cost / 200 req | latency | LLM |
|---|---|---|---|---|---|---|
| BM25 baseline | 0.175 | 0.415 | 0.278 | $0 | ms | no |
| **1. Hybrid retrieval + learned fusion** | 0.520 | 0.730 | 0.613 | $0 | 3 ms | no |
| **2. + LLM listwise reranker (Haiku 5.5)** | **0.575** | 0.780 | **0.665** | **$0.11** | 0.3 s | 1 call |
| **3. Agentic cascade (Haiku 5.5)** | 0.570 | **0.790** | 0.661 | $0.25 | ~0.8 s* | multi-turn |

\* escalated rows only.

**Recommendation: method 2 in production** (`predict_product_id` default) — best accuracy per
dollar, one call per requirement, calibrated confidence (≥ 0.8 → 85.7 % accurate on half of the
traffic: auto-accept those, route the rest to a human), and it degrades to method 1 without an API.
Method 1 is the free, offline fallback; method 3 is kept for interactive / vague requests.

**Highest-value next steps (data, not models):**
1. **Project context**: requirements of the same tender usually share one series — use the other
   positions of the project (or the customer's past orders) as a feature; this targets exactly the
   vendor-neutral errors above.
2. **Label audit** of inconsistent historical matches (accessory vs. main product).
3. **Recall** (the stage-2 ceiling): dense multilingual embeddings / a bi-encoder fine-tuned on
   the labeled pairs as an additional retriever; query rewriting for vague headlines.
4. **Human-in-the-loop**: log reviewer corrections as new history (the history kNN uses them
   immediately, no retraining).

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env                       # add ANTHROPIC_API_KEY for methods 2-3
python -m unittest discover -s tests -t .  # 27 tests, no API key needed
python -m experiments.method1_hybrid       # ~2 min, CPU only
python -m experiments.method2_rerank       # LLM calls cached in .cache/
python -m experiments.method3_agent
```

```python
from src.tasks import predict_product_id            # method 2 (default)
from src.tasks import predict_product_id_hybrid     # method 1
from src.tasks import predict_product_id_agentic    # method 3
```
