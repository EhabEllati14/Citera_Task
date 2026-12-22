# Product Matching — Solution Overview

Three methods that match German tender requirements to Duravit catalog products, built on each
other and evaluated on the **same leakage-free hold-out** (200 requirements, models fit on the
other 800). Full analysis, ablations and error analysis: **[RESULTS.md](RESULTS.md)**.

```mermaid
flowchart LR
    R[Requirement text] --> P[Preprocessing<br/>umlauts, abbreviations,<br/>order numbers, mm sizes]
    P --> S1[Method 1: hybrid retrieval<br/>BM25 + char TF-IDF + headline<br/>+ history kNN + codes + dims + prior]
    S1 --> LTR[Learned fusion<br/>gradient boosting re-ranks top-50]
    LTR -->|top-20| M2[Method 2: LLM listwise reranker<br/>claude-haiku-5-5]
    M2 -->|confidence >= 0.8| OUT[product_id]
    M2 -->|confidence < 0.8| M3[Method 3: tool-using agent<br/>search / filter / get / submit]
    M3 --> OUT
    LTR -.->|no API key / failure| OUT
```

| Method | acc@1 | recall@5 | MRR | cost / 200 req | latency |
|---|---|---|---|---|---|
| BM25 baseline | 0.175 | 0.415 | 0.278 | $0 | ms |
| 1. Hybrid retrieval + learned fusion | 0.520 | 0.730 | 0.613 | $0 | 3 ms |
| **2. + LLM reranker — default** | **0.575** | 0.780 | **0.665** | $0.11 | 0.3 s |
| 3. Agentic cascade | 0.570 | **0.790** | 0.661 | $0.25 | ~0.8 s |

**Recommendation:** method 2 in production. Its confidence is calibrated (≥ 0.8 → 85.7 %
accurate on half of the traffic: auto-accept those, send the rest to review), and it falls back
to method 1 when no API is available. The data caps accuracy: identical requirement texts carry different labels
(82 groups), so no method can exceed 0.898 acc@1, and 16 % of the test rows contradict an identical
training row. The remaining errors need project context, not a bigger model (see RESULTS.md →
*Data analysis* and *Next steps*).

### Repository layout

| Path | Content |
|---|---|
| `src/preprocessing.py` | normalisation, abbreviation expansion, order-number and dimension extraction |
| `src/retrieval.py` | retrievers (Strategy pattern): BM25, char TF-IDF, headline, history kNN, codes, dimensions, prior |
| `src/matchers.py` | `ProductMatcher` interface, `HybridMatcher`, `LearnedFusionMatcher` (method 1) |
| `src/llm.py`, `src/llm_anthropic.py` | provider-agnostic LLM client (Claude / OpenAI), structured JSON, cache, cost tracking |
| `src/rerankers.py` | `LLMRerankMatcher` (method 2) |
| `src/agent.py` | `AgentMatcher`, `CascadeMatcher` (method 3) |
| `src/tasks.py` | deliverables: `predict_product_id` (method 2), `_hybrid`, `_llm_rerank`, `_agentic` |
| `src/evaluate.py` | provided accuracy + recall@k, MRR, fixed hold-out, k-fold |
| `experiments/` | data analysis + one reproducible experiment per method (baselines, tuning, ablations, model comparison) |
| `results/` | metrics, per-row decisions, error files, run logs |
| `tests/` | 25 unit / contract / regression tests (run in GitHub Actions CI, no API key needed) |

### Quick start

```bash
pip install -r requirements.txt
cp .env.example .env                       # ANTHROPIC_API_KEY for methods 2-3 (optional)
python -m unittest discover -s tests -t .
python -m experiments.method1_hybrid       # then method2_rerank, method3_agent
```

```python
from src.tasks import predict_product_id   # list of product_ids, same order as the input rows
```

---

# Original challenge description

# Data Challenge: Product Matching System

## Problem Description

This challenge involves developing a product matching system for a manufacturer of sanitary products (toilets, etc.). The manufacturer frequently receives requests from construction projects inquiring about products that meet specific requirements. The challenge is to develop 1 to 3 algorithms that can match these requirements to the appropriate products in the manufacturer's catalog.

The data consists of two main components:
- `data/products.csv`: Contains the manufacturer's product catalog with detailed descriptions. This file has the following columns:
  - `product_id`: A unique identifier for each product.
  - `name`: The name of the product, includes some key properties.
  - `description`: A description of the product, outlining its properties.
  - `category`: The product’s category (less critical).
- `data/requirements.csv`: Contains labeled data where requirements are matched with their corresponding product IDs. This file has the following columns:
  - `requirement`: A short description of the requirement as received.
  - `requirement_detail`: A more detailed explanation of the requirement.
  - `product_id`: The ID of the product historically selected for this requirement, matching `data/products.csv`’s `product_id`.
In practice, only `requirement` and `requirement_detail` are available to the manufacturer; The `product_id` needs to be selected by them based on the requirement data and product catalog.

The goal is to implement an algorithm that can accurately match requirement text to specific products, helping the manufacturer efficiently respond to construction project inquiries.

## Code Structure

The codebase is organized as follows:

### Data Loading (`src/load_data.py`)
- Contains helper functions to load the product and requirements data
- `load_products()`: Loads the product catalog
- `load_requirements()`: Loads the requirements dataset

### Task Implementation (`src/tasks.py`)
- Contains the main deliverable: `predict_product_id(df: pd.DataFrame) -> Iterable[str]`
- This function should match requirements to product IDs
- It takes in a dataframe with the same structure as `requirements.csv` without the `product_id` column and returns `list` of matching product_ids in the same order as the entries in the dataframe
- Designed to work with any requirement data, not just the provided dataset

### Evaluation (`src/evaluate.py`)
- Provides helper functions for evaluating the matching algorithm
- Includes an accuracy metric
- Can be used to assess the performance of different matching approaches
- `evaluate_product_prediction(data: pd.DataFrame, predict_product_id: Callable[[pd.DataFrame], Iterable[str]]) -> float`: Takes in the full `requirements.csv` dataframe as well as the `predict_product_id` function, returns the accuracy of matching on the dataset.

### Visualization (`visualization/`)
- Contains Jupyter notebooks for data exploration and visualization:
  - `products.ipynb`: Visualization of the product dexcriptions
  - `requirements.ipynb`: Visualization of the requirements (texts)

## Tasks

1. **Data Analysis and Preprocessing**
   - Examine and understand the data structure
   - Clean and preprocess the data as needed
   - Potentially identify patterns and relationships between requirements and products
   - This should not be the main focus

2. **Algorithm Development**
   - Experiment with and implement 1 to 3 method(s) to predict product IDs from requirements
   - Consider various approaches
   - Think about the reasoning behind (the) chosen approach(es)
   - You can experiment with methods e.g. in jupyter notebooks

3. **Evaluation Framework**
   - If helpful, develop appropriate metrics to evaluate the matching methods
   - Implement evaluation procedures
   - Compare different approaches

4. **Implementation**
   - Implement the `predict_product_id` function (or multiple functions with this signature - one for each method)
   - Ensure it works with the specified input format (DataFrame with 'requirement' and 'requirement_detail' columns)

5. **Analysis and Documentation**
   - Compare different approaches. You do not need to implement all of them, you just need to be able to talk about them
   - Think about advantages and disadvantages
   - Run all code even if incomplete or unoptimized and document evaluation results

## Additional Notes

- **Partial Coverage**: It's acceptable if the algorithm only works for a subset of products. Consider how to extend it to handle all cases.

- **Multiple Approaches**: Consider various approaches to solve the problem:
  They do not necessarily need to be data-driven. Keep in mind the reasoning behind your chosen approach(es). This is an open-ended problem. Be arbitrarily creative in your approaches.

- **Realistic Expectations**: This is a challenging problem. The focus is on:
  - Approach development
  - Implementation capability
  - Evaluation methodology
  The solution doesn't need to be perfect. We care about how you approach this problem, which methods you come up with and how you go about iterating on them.

- **Tools and Resources**:
  - You may use any tools (ChatGPT, Cursor, etc.)
  - Any libraries can be used
  - An OPENAI_API_KEY is provided for working with OpenAI models

- **Documentation**:
  - Document all approaches and experiments (do not delete any code you wrote)
  - Use .py or .ipynb files for documentation
  - Keep experimental code for review
  - Only the final `predict_product_id` function should be clean, experiments can be written in jupyter notebooks and can be arbitrarily messy
