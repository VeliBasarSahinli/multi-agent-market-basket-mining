"""Agent 5 – Algorithm Execution: run Apriori, Eclat and FP-Growth on the same baskets
with the same parameters, measure runtime and peak memory, generate association rules.

Input : workspace/04_baskets_clean.json (or 03_baskets.json if outlier treatment did not run)
Output: workspace/05_mining/<algorithm>_itemsets.parquet, <algorithm>_rules.parquet, summary.json
"""
from __future__ import annotations

import math
import statistics
import time

import pandas as pd

from algorithms import ALGORITHMS, generate_rules
from algorithms.measure import measure
from core import workspace
from core.config import DEFAULTS


def load_transactions(part: str = "train", file_name: str | None = None):
    """Baskets of stock codes -> lists of integer item ids (same encoding for every algorithm)."""
    file_name = file_name or workspace.current_baskets_file()
    data = workspace.read_json(file_name)
    codes = sorted({c for b in data["train"]["baskets"] for c in b})
    item_id = {c: i for i, c in enumerate(codes)}
    tx = [[item_id[c] for c in b if c in item_id] for b in data[part]["baskets"]]
    return tx, codes, file_name


def _labels() -> dict[str, str]:
    items = pd.read_csv(workspace.require("03_items.csv"), dtype=str)
    return dict(zip(items["stock_code"], items["description"]))


def run_algorithms(min_support: float = DEFAULTS["min_support"], min_confidence: float = DEFAULTS["min_confidence"],
                   max_len: int | None = DEFAULTS["max_len"], algorithms: list[str] | None = None,
                   repeats: int = DEFAULTS["repeats"], measure_memory: bool = True) -> dict:
    algorithms = algorithms or list(DEFAULTS["algorithms"])
    unknown = [a for a in algorithms if a not in ALGORITHMS]
    if unknown:
        raise ValueError(f"unknown algorithm(s) {unknown}; choose from {list(ALGORITHMS)}")
    if not 0 < min_support < 1:
        raise ValueError("min_support is a fraction, e.g. 0.01 for 1 %")
    if min_support < 0.002:
        raise ValueError("min_support below 0.002 creates millions of itemsets; use >= 0.002")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")

    tx, codes, input_file = load_transactions("train")
    n = len(tx)
    # support >= min_support  <=>  count >= min_support * n.  The small tolerance stops floating-point noise
    # from raising the threshold by one (0.07 * 100 = 7.000000000000001 must give 7, not 8).
    min_count = max(1, math.ceil(min_support * n - 1e-9))
    labels = _labels()

    workspace.invalidate_after(5)
    out_dir = workspace.path("05_mining")
    out_dir.mkdir(parents=True, exist_ok=True)

    def names(itemset):
        return [codes[i] for i in itemset]

    def text(itemset):
        return " + ".join(labels.get(codes[i], codes[i]) for i in itemset)

    results = {}
    for name in algorithms:
        run = measure(name, tx, min_count, max_len, repeats, measure_memory)       # in a process of its own
        itemsets, runtimes, peak_mb = run["itemsets"], run["runtimes"], run["peak_memory_mb"]

        start = time.perf_counter()
        rules = generate_rules(itemsets, n, min_confidence)
        rule_seconds = time.perf_counter() - start

        pd.DataFrame({
            "items": [names(s) for s in itemsets], "itemset": [text(s) for s in itemsets],
            "length": [len(s) for s in itemsets], "count": list(itemsets.values()),
            "support": [c / n for c in itemsets.values()],
        }).sort_values("support", ascending=False).to_parquet(out_dir / f"{name}_itemsets.parquet", index=False)
        pd.DataFrame([{
            "antecedent": names(r["antecedent"]), "consequent": names(r["consequent"]),
            "antecedent_text": text(r["antecedent"]), "consequent_text": text(r["consequent"]),
            **{k: r[k] for k in ("support", "confidence", "lift", "leverage", "conviction")},
        } for r in rules], columns=["antecedent", "consequent", "antecedent_text", "consequent_text", "support",
                                    "confidence", "lift", "leverage", "conviction"]
        ).to_parquet(out_dir / f"{name}_rules.parquet", index=False)

        by_len: dict[int, int] = {}
        for s in itemsets:
            by_len[len(s)] = by_len.get(len(s), 0) + 1
        results[name] = {
            "runtime_seconds": round(statistics.median(runtimes), 4),
            "runtimes_all": [round(t, 4) for t in runtimes],
            "rule_generation_seconds": round(rule_seconds, 4),
            "peak_memory_mb": None if peak_mb is None else round(peak_mb, 2),
            "frequent_itemsets": len(itemsets),
            "itemsets_by_length": {str(k): v for k, v in sorted(by_len.items())},
            "rules": len(rules),
        }

    summary = {
        "input_file": input_file, "transactions": n, "distinct_items": len(codes), "min_count": min_count,
        "parameters": {"min_support": min_support, "min_confidence": min_confidence,
                       "max_len": max_len, "repeats": repeats},
        "algorithms": results,
    }
    workspace.write_json("05_mining/summary.json", summary)
    return summary
