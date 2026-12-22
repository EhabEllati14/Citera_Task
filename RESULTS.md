# Product Matching — Solution & Results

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

Model comparison on the same first 20 test rows (`results/method2_model_comparison.csv`):
claude-haiku-5-5 0.45, claude-opus-5-5 0.45 (method 1: 0.35). Opus would cost ≈ $4.06 per 200
requests (thinking tokens) vs. $0.11 for Haiku → **Haiku chosen**; the full Opus run was skipped
to stay within budget, so this comparison is indicative only (n = 20).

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
