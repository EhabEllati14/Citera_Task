"""Data analysis (task 1): structure, quality issues and the label-noise accuracy ceiling.

Run from the project root:  python -m experiments.data_analysis
Writes results/data_analysis.txt. Raw CSVs are never modified: all cleaning
happens in code (src/preprocessing.py), so it applies identically to new data.
"""

from __future__ import annotations

import pandas as pd

from src.config import RESULTS_DIR
from src.evaluate import holdout_split
from src.load_data import load_products, load_requirements
from src.preprocessing import extract_codes, requirement_text

KEY = ["requirement", "requirement_detail"]


def accuracy_ceiling(df: pd.DataFrame) -> float:
    """Best possible acc@1 for any deterministic method: identical texts get one answer,
    so within each group of identical requirements only the majority label can be right."""
    groups = df.fillna("").groupby(KEY)["product_id"]
    lost = (groups.size() - groups.agg(lambda s: s.value_counts().iloc[0])).sum()
    return 1 - lost / len(df)


def main() -> None:
    products, requirements = load_products(), load_requirements()
    raw = (RESULTS_DIR.parent / "data" / "requirements.csv").read_text(encoding="utf-8")
    text = requirement_text(requirements)
    ids = set(products["product_id"])
    counts = requirements["product_id"].value_counts()
    filled = requirements.fillna("")
    dup = filled.groupby(KEY)["product_id"].agg(["nunique", "size"])
    dup = dup[dup["size"] > 1]
    train, test = holdout_split(requirements)
    train_labels = train.fillna("").groupby(KEY)["product_id"].agg(set).rename("train_labels").reset_index()
    joined = test.fillna("").merge(train_labels, on=KEY, how="left")
    seen = joined["train_labels"].notna()
    contradicted = seen & ~joined.apply(
        lambda row: isinstance(row["train_labels"], set) and row["product_id"] in row["train_labels"], axis=1
    )

    id_in_text = 100 * sum(y in t for y, t in zip(requirements["product_id"], text)) / len(requirements)
    conflicts = dup[dup["nunique"] > 1]

    lines = [
        "== Catalog ==",
        f"products: {len(products)}, categories: {products['category'].nunique()} "
        f"(Keramik {100 * (products['category'] == 'Keramik').mean():.0f} %)",
        f"product_id lengths: {sorted(products['product_id'].str.len().unique().tolist())} "
        "(read as text: leading zeros, alphanumeric ids like 45620900A1)",
        f"products sharing an identical description with another product: {products['description'].duplicated().sum()} "
        "(variants differ only in name / id suffix, e.g. WonderGliss, HYG)",
        "",
        "== Requirements ==",
        f"rows: {len(requirements)}, distinct target products: {requirements['product_id'].nunique()}, "
        f"targets seen once: {(counts == 1).sum()}, most frequent target: {counts.iloc[0]} rows",
        f"all targets exist in the catalog: {requirements['product_id'].isin(ids).all()}",
        f"missing: requirement {requirements['requirement'].isna().sum()}, "
        f"requirement_detail {requirements['requirement_detail'].isna().sum()}",
        f"non-breaking spaces in raw file: {raw.count(chr(160))}; median detail length: "
        f"{int(requirements['requirement_detail'].fillna('').str.len().median())} chars",
        f"exact target id written in the text: {id_in_text:.1f} %",
        f"rows citing more than one catalog id (main product + accessories): "
        f"{sum(len([c for c in extract_codes(t) if c in ids]) > 1 for t in text)}",
        "",
        "== Label consistency (the accuracy ceiling) ==",
        f"groups of identical requirement texts: {len(dup)} ({int(dup['size'].sum())} rows); "
        f"with conflicting labels: {len(conflicts)} ({int(conflicts['size'].sum())} rows)",
        f"max achievable acc@1 on the full data for ANY deterministic method: {accuracy_ceiling(requirements):.3f}",
        f"hold-out: {int(seen.sum())} of {len(test)} test rows have an identical text in train; "
        f"for {int(contradicted.sum())} of them the train label differs (contradiction)",
    ]
    report = "\n".join(lines)
    print(report)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_analysis.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
