"""Agent 6 – Evaluation: compare the three algorithms with the measures of association
rule mining, using the hold-out baskets where applicable.

  * output size   : number of frequent itemsets (per length) and rules
  * rule quality  : support, confidence, lift (mean / median), share of rules with lift > 1
  * agreement     : Jaccard similarity of the itemsets found by every pair of algorithms
  * hold-out      : confidence / lift of the rules re-measured on unseen test baskets, and
                    hit-rate@5 of a "customers also bought" recommender built from the rules
                    (hide one item of a test basket, recommend 5 items from the rest)
  * efficiency    : runtime and peak memory (from Agent 5), Friedman test when repeats >= 5

Input : workspace/05_mining/*, baskets file used by Agent 5
Output: workspace/06_evaluation.json
"""
from __future__ import annotations

import random
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from core import workspace
from core.config import DEFAULTS

HIT_K = 5
MAX_TEST_BASKETS = 3000
MIN_RUNS_FOR_TEST = 5         # with fewer timed runs the Friedman test can hardly show any difference


def _bitsets(baskets: list[list[str]]) -> dict[str, int]:
    bits: dict[str, int] = defaultdict(int)
    for tid, b in enumerate(baskets):
        for item in b:
            bits[item] |= 1 << tid
    return bits


def _support(bits: dict[str, int], items, n_all: int) -> int:
    acc = (1 << n_all) - 1
    for i in items:
        acc &= bits.get(i, 0)
        if not acc:
            return 0
    return acc.bit_count()


def _holdout_rule_quality(rules: pd.DataFrame, test: list[list[str]]) -> dict:
    if rules.empty or not test:
        return {"rules_evaluated": 0}
    n = len(test)
    bits = _bitsets(test)
    conf, lifts, drift = [], [], []
    for r in rules.itertuples():
        a = _support(bits, r.antecedent, n)
        if a == 0:
            continue
        ab = _support(bits, list(r.antecedent) + list(r.consequent), n)
        b = _support(bits, r.consequent, n)
        c = ab / a
        conf.append(c)
        lifts.append(c / (b / n) if b else 0.0)
        drift.append(abs(c - r.confidence))
    return {
        "rules_evaluated": len(conf),
        "mean_test_confidence": round(float(np.mean(conf)), 4) if conf else None,
        "mean_abs_confidence_change": round(float(np.mean(drift)), 4) if drift else None,
        "share_rules_test_lift_gt_1": round(float(np.mean(np.array(lifts) > 1)), 4) if lifts else None,
    }


def _hit_rate(rules: pd.DataFrame, test: list[list[str]], seed: int = 42) -> dict:
    """Leave-one-out recommendation on hold-out baskets with at least 2 items
    (a random sample of at most MAX_TEST_BASKETS of them)."""
    baskets = [b for b in test if len(b) >= 2]
    rng = random.Random(seed)
    if len(baskets) > MAX_TEST_BASKETS:
        baskets = rng.sample(baskets, MAX_TEST_BASKETS)
    ranked = [(frozenset(r.antecedent), list(r.consequent))
              for r in rules.sort_values(["confidence", "lift"], ascending=False).itertuples()]
    hits = covered = 0
    for b in baskets:
        hidden = rng.choice(b)
        rest = set(b) - {hidden}
        recs: list[str] = []
        for ante, cons in ranked:
            if ante <= rest:
                for c in cons:
                    if c not in rest and c not in recs:
                        recs.append(c)
                if len(recs) >= HIT_K:
                    break
        covered += bool(recs)
        hits += hidden in recs[:HIT_K]
    n = max(1, len(baskets))
    # hits and tested baskets only together, in one sentence: the bare size of the hit-rate sample was once taken for
    # the size of the hold-out set (3,000 vs. 3,844) and once for the number of hits ("371 of 395")
    return {f"hit_rate_at_{HIT_K}": round(hits / n, 4),
            "hit_rate_result": f"{hits} of {len(baskets)} tested hold-out baskets had their hidden item among the "
                               f"{HIT_K} recommended items",
            "coverage": round(covered / n, 4)}


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else round(len(a & b) / len(a | b), 4)


def evaluate_results(top_k: int = DEFAULTS["top_k"]) -> dict:
    summary = workspace.read_json("05_mining/summary.json")
    data = workspace.read_json(summary["input_file"])
    test = data["test"]["baskets"]
    mining_dir = workspace.require("05_mining")

    per_algo, itemset_sets, cache = {}, {}, {}
    for name, res in summary["algorithms"].items():
        itemsets = pd.read_parquet(mining_dir / f"{name}_itemsets.parquet")
        rules = pd.read_parquet(mining_dir / f"{name}_rules.parquet")
        itemset_sets[name] = {tuple(x) for x in itemsets["items"]}

        key = frozenset((tuple(a), tuple(c)) for a, c in zip(rules["antecedent"], rules["consequent"]))
        if key not in cache:   # identical rule sets are evaluated only once
            cache[key] = (_holdout_rule_quality(rules, test), _hit_rate(rules, test))
        holdout, hit = cache[key]

        per_algo[name] = {
            "frequent_itemsets": res["frequent_itemsets"],
            "itemsets_by_length": res["itemsets_by_length"],
            "rules": res["rules"],
            "runtime_seconds": res["runtime_seconds"],
            "peak_memory_mb": res["peak_memory_mb"],
            "rule_quality": {
                "mean_support": round(float(rules["support"].mean()), 4) if len(rules) else None,
                "mean_confidence": round(float(rules["confidence"].mean()), 4) if len(rules) else None,
                "median_lift": round(float(rules["lift"].median()), 3) if len(rules) else None,
                "max_lift": round(float(rules["lift"].max()), 2) if len(rules) else None,
                "share_lift_gt_1": round(float((rules["lift"] > 1).mean()), 4) if len(rules) else None,
            },
            "holdout": {**holdout, **hit},
            "top_rules": [f"{r.antecedent_text} -> {r.consequent_text} (conf {r.confidence:.2f}, lift {r.lift:.1f})"
                          for r in rules.head(top_k).itertuples()],
        }

    names = list(per_algo)
    pairs = list(combinations(names, 2))
    agreement = {f"{a} vs {b}": _jaccard(itemset_sets[a], itemset_sets[b]) for a, b in pairs}
    # exact set comparison (a rounded Jaccard of 0.99996 would look like 1.0);
    # None = not applicable, only one algorithm was run
    identical = all(itemset_sets[a] == itemset_sets[b] for a, b in pairs) if pairs else None
    fastest = min(names, key=lambda a: per_algo[a]["runtime_seconds"])
    with_mem = [a for a in names if per_algo[a]["peak_memory_mb"] is not None]
    lowest_mem = min(with_mem, key=lambda a: per_algo[a]["peak_memory_mb"]) if with_mem else None

    significance = None
    runs = [summary["algorithms"][a]["runtimes_all"] for a in names]
    if len(names) >= 3 and min(map(len, runs)) >= MIN_RUNS_FOR_TEST:
        with np.errstate(invalid="ignore"):        # all runtimes equal: no ranks, p is not a number
            stat, p = stats.friedmanchisquare(*runs)
        significance = {"test": "Friedman (runtimes of repeated runs)", "statistic": round(float(stat), 3),
                        "p_value": float(p), "significant_at_0.05": bool(p < 0.05)}

    result = {
        "parameters": summary["parameters"], "transactions": summary["transactions"],
        "holdout_baskets": len(test), "algorithms": per_algo,
        "itemset_agreement_jaccard": agreement,
        "all_algorithms_identical_output": identical,
        "fastest_algorithm": fastest, "lowest_memory_algorithm": lowest_mem,
        "runtime_significance": significance,
    }
    workspace.write_json("06_evaluation.json", result)
    return result
