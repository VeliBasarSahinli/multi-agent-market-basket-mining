"""Agent 4 – Outlier Detection.

Abnormal baskets in this web shop are the very large ones (wholesale customers buying
hundreds of different products in one invoice). They are the "robot sessions" of this
dataset: few in number, but they create a huge number of item combinations, distort
co-occurrence counts and make the mining much slower.

Two phases, so the main agent can ask the user before data changes permanently:
  detect  -> workspace/04_outliers.json         (nothing is removed)
  apply   -> workspace/04_baskets_clean.json    (outliers removed, or data kept as it is)
"""
from __future__ import annotations

import numpy as np

from core import workspace
from core.config import DEFAULTS

METHODS = ("iqr", "zscore_log")


def detection_summary() -> str:
    """The result of the last detection in words, computed from the workspace files. Every number stands next to what
    it belongs to; the user decides about the removal with this text (agents/outlier_question.py)."""
    data = workspace.read_json("03_baskets.json")
    det = workspace.read_json("04_outliers.json")
    n = {part: len(data[part]["baskets"]) for part in ("train", "test")}
    out = {part: len(det[f"{part}_invoices"]) for part in ("train", "test")}

    def share(a: int, b: int) -> str:
        return f"{a:,} of {b:,} baskets ({a / b:.2%})" if b else "no baskets"

    sizes = [len(b) for b in data["train"]["baskets"]]
    in_outliers = sum(s for s in sizes if s > det["threshold"]) / sum(sizes)
    return (f"Outlier Detection ({det['method']}, k={det['k']:g}): a basket with more than "
            f"{round(float(det['threshold']), 2):g} different items is abnormally large. "
            f"Training data: {share(out['train'], n['train'])}; these hold {in_outliers:.1%} of all item "
            f"occurrences. Hold-out test data: {share(out['test'], n['test'])}. "
            f"Training and test together: {share(sum(out.values()), sum(n.values()))}.")


def detect_outliers(method: str = DEFAULTS["outlier_method"], k: float = DEFAULTS["outlier_k"]) -> dict:
    """Flag baskets whose size (number of distinct items) is abnormally large.

    iqr        : size > Q3 + k * IQR                       (Tukey's fence, k=3 -> "far out")
    zscore_log : log(size) > mean + k * std of log(size)    (sizes are right-skewed)
    The threshold is learnt on the training baskets and applied to train and test.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    data = workspace.read_json("03_baskets.json")
    tr_sizes = np.array([len(b) for b in data["train"]["baskets"]])

    if method == "iqr":
        q1, q3 = np.percentile(tr_sizes, [25, 75])
        threshold = q3 + k * (q3 - q1)
        rule = f"basket size > Q3 + {k}*IQR = {q3:g} + {k}*{q3 - q1:g}"
    else:
        logs = np.log(tr_sizes)
        threshold = float(np.exp(logs.mean() + k * logs.std()))
        rule = f"log(size) > mean + {k}*std"

    flagged = {}
    for part in ("train", "test"):
        flagged[part] = [inv for inv, b in zip(data[part]["invoices"], data[part]["baskets"]) if len(b) > threshold]

    workspace.invalidate_after(3)        # old detection / cleaned baskets are no longer valid
    workspace.write_json("04_outliers.json", {"method": method, "k": k, "threshold": threshold,
                                              "train_invoices": flagged["train"],
                                              "test_invoices": flagged["test"]})
    n_train = len(tr_sizes)
    item_occurrences = tr_sizes.sum()
    out_occ = int(tr_sizes[tr_sizes > threshold].sum())
    return {
        "method": method, "rule": rule, "threshold_items_per_basket": round(float(threshold), 2),
        "outliers_train": len(flagged["train"]), "outliers_test": len(flagged["test"]),
        "outliers_total": len(flagged["train"]) + len(flagged["test"]),
        "baskets_train": n_train,
        "outlier_share_train": round(len(flagged["train"]) / n_train, 4),
        "share_of_item_occurrences_in_outliers": round(out_occ / item_occurrences, 4),
        "largest_basket_sizes": sorted(tr_sizes.tolist(), reverse=True)[:5],
        "data_changed": False, "summary_text": detection_summary(),
        "next_step": "ask the user, then run apply_outlier_decision(remove=true/false)",
    }


def apply_outlier_decision(remove: bool) -> dict:
    data = workspace.read_json("03_baskets.json")
    det = workspace.read_json("04_outliers.json")
    removed = {"train": 0, "test": 0}
    if remove:
        for part in ("train", "test"):
            bad = set(det[f"{part}_invoices"])
            pairs = [(i, b) for i, b in zip(data[part]["invoices"], data[part]["baskets"]) if i not in bad]
            removed[part] = len(data[part]["invoices"]) - len(pairs)
            data[part] = {"invoices": [i for i, _ in pairs], "baskets": [b for _, b in pairs]}
    workspace.invalidate_after(4)
    workspace.write_json("04_baskets_clean.json", data)
    return {
        "decision": "removed" if remove else "kept (no change)",
        "removed_train": removed["train"], "removed_test": removed["test"],
        "removed_total": removed["train"] + removed["test"],
        "baskets_train_after": len(data["train"]["baskets"]),
        "baskets_test_after": len(data["test"]["baskets"]),
        "output_file": "04_baskets_clean.json",
    }
