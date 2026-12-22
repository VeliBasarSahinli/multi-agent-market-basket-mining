"""Agent 2 – Data Filtering: remove invalid, duplicate and irrelevant records,
optionally sample the invoices (scalability runs), and set aside a hold-out test part.

Input : workspace/01_transformed.parquet
Output: workspace/02_train.parquet, workspace/02_test.parquet  (split by invoice)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import workspace
from core.config import DEFAULTS

# real products have a 5-digit stock code with an optional letter suffix (85123A, 15056BL);
# POST, DOT, M, D, C2, BANK CHARGES, AMAZONFEE, gift vouchers ... are not products
PRODUCT_CODE = r"^\d{5}[A-Z]{0,2}$"


def filter_data(country: str | None = None, sample_fraction: float = DEFAULTS["sample_fraction"],
                test_fraction: float = DEFAULTS["test_fraction"], seed: int = DEFAULTS["seed"]) -> dict:
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be in [0, 1)")

    df = pd.read_parquet(workspace.require("01_transformed.parquet"))
    rows_before = len(df)
    removed = []

    def drop(mask, rule):
        nonlocal df
        mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
        removed.append({"rule": rule, "rows_removed": int(mask.sum())})
        df = df[~mask]

    drop(df["is_cancelled"], "cancelled invoices (invoice number starts with C)")
    drop(df["is_adjustment"], "bad-debt adjustments (invoice number starts with A)")
    drop(df["quantity"] <= 0, "quantity <= 0")
    drop(df["unit_price"] <= 0, "unit price <= 0 (free items, manual corrections)")
    drop(df["description"].isna(), "missing description")
    drop(~df["stock_code"].str.match(PRODUCT_CODE), "not a product (postage, fees, discounts, manual)")
    drop(df.duplicated(), "duplicate rows")
    if country:
        if country not in set(df["country"]):
            top = df["country"].value_counts().head(8).index.tolist()
            raise ValueError(f"unknown country {country!r}; most common countries: {top}")
        drop(df["country"] != country, f"country is not {country}")

    rng = np.random.default_rng(seed)
    invoices = np.array(sorted(df["invoice_no"].unique()))
    if sample_fraction < 1:
        keep = rng.choice(invoices, size=max(1, round(len(invoices) * sample_fraction)), replace=False)
        drop(~df["invoice_no"].isin(set(keep)), f"sampling: keep {sample_fraction:.0%} of the invoices")
        invoices = np.array(sorted(keep))

    shuffled = rng.permutation(invoices)
    n_test = round(len(invoices) * test_fraction)
    test_ids = set(shuffled[:n_test])
    is_test = df["invoice_no"].isin(test_ids)

    workspace.invalidate_after(2)
    df[~is_test].to_parquet(workspace.path("02_train.parquet"), index=False)
    df[is_test].to_parquet(workspace.path("02_test.parquet"), index=False)

    return {
        "output_files": ["02_train.parquet", "02_test.parquet"],
        "rows_before": rows_before,
        "rows_after": len(df),
        "rows_removed_total": rows_before - len(df),
        "removed_by_rule": removed,
        "invoices_total": int(len(invoices)),
        "invoices_train": int(len(invoices) - n_test),
        "invoices_test_holdout": int(n_test),
        "distinct_products": int(df["stock_code"].nunique()),
        "countries": int(df["country"].nunique()),
        "parameters": {"country": country, "sample_fraction": sample_fraction,
                       "test_fraction": test_fraction, "seed": seed},
    }
