"""Agent 3 – Feature Extraction: build the representation association rule mining needs —
transactions of items. One invoice (one checkout on the web shop) = one basket,
items = distinct product stock codes in it.

Input : workspace/02_train.parquet, 02_test.parquet
Output: workspace/03_baskets.json   {"train": {"invoices": [...], "baskets": [[code, ...], ...]}, "test": {...}}
        workspace/03_items.csv      stock_code, description, baskets_train, support_train
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import workspace
from core.config import DEFAULTS


def _baskets(df: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    grouped = df.groupby("invoice_no")["stock_code"].agg(lambda s: sorted(set(s)))
    return grouped.index.tolist(), grouped.tolist()


def build_baskets(min_basket_size: int = DEFAULTS["min_basket_size"]) -> dict:
    """min_basket_size: drop baskets with fewer distinct items (1 = keep all baskets)."""
    if min_basket_size < 1:
        raise ValueError("min_basket_size must be >= 1")
    train = pd.read_parquet(workspace.require("02_train.parquet"))
    test = pd.read_parquet(workspace.require("02_test.parquet"))

    tr_inv, tr_b = _baskets(train)
    te_inv, te_b = _baskets(test)
    dropped = sum(len(b) < min_basket_size for b in tr_b + te_b)

    def keep(invoices, baskets):
        pairs = [(i, b) for i, b in zip(invoices, baskets) if len(b) >= min_basket_size]
        return [i for i, _ in pairs], [b for _, b in pairs]

    tr_inv, tr_b = keep(tr_inv, tr_b)
    te_inv, te_b = keep(te_inv, te_b)

    # item catalogue: the most common description of every stock code
    both = pd.concat([train, test])
    labels = both.groupby("stock_code")["description"].agg(lambda s: s.value_counts().index[0])
    counts = pd.Series([c for b in tr_b for c in b]).value_counts()
    items = pd.DataFrame({"stock_code": labels.index, "description": labels.values})
    items["baskets_train"] = items["stock_code"].map(counts).fillna(0).astype(int)
    items["support_train"] = items["baskets_train"] / max(1, len(tr_b))
    items = items.sort_values("baskets_train", ascending=False)

    workspace.invalidate_after(3)
    workspace.write_json("03_baskets.json", {"train": {"invoices": tr_inv, "baskets": tr_b},
                                             "test": {"invoices": te_inv, "baskets": te_b}})
    items.to_csv(workspace.path("03_items.csv"), index=False)

    sizes = np.array([len(b) for b in tr_b])
    top = items.head(5)
    return {
        "representation": "transactions: one basket per invoice, items = product stock codes",
        "output_files": ["03_baskets.json", "03_items.csv"],
        "min_basket_size": min_basket_size,
        "baskets_dropped_too_small": dropped,
        "baskets_train": len(tr_b),
        "baskets_test_holdout": len(te_b),
        "baskets_total": len(tr_b) + len(te_b),
        "distinct_items_train": int((items["baskets_train"] > 0).sum()),
        "basket_size": {"mean": round(float(sizes.mean()), 2), "median": float(np.median(sizes)),
                        "p95": float(np.percentile(sizes, 95)), "max": int(sizes.max()),
                        "single_item_baskets": int((sizes == 1).sum())},
        "top_items": [{"item": r.description, "baskets": int(r.baskets_train),
                       "support": round(float(r.support_train), 4)} for r in top.itertuples()],
    }
