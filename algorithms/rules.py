"""Association rules from frequent itemsets (shared by all three algorithms).

For a frequent itemset Z and every non-empty proper subset X of it:

    rule        X -> Y           with  Y = Z \\ X
    support     = count(Z) / N
    confidence  = count(Z) / count(X)
    lift        = confidence / support(Y)          (> 1: X and Y appear together more than by chance)
    leverage    = support(Z) - support(X) * support(Y)
    conviction  = (1 - support(Y)) / (1 - confidence)
"""
from __future__ import annotations

from itertools import combinations

Itemset = tuple[int, ...]


def generate_rules(itemsets: dict[Itemset, int], n_transactions: int, min_confidence: float) -> list[dict]:
    rules = []
    for itemset, count in itemsets.items():
        if len(itemset) < 2:
            continue
        support = count / n_transactions
        for r in range(1, len(itemset)):
            for antecedent in combinations(itemset, r):
                confidence = count / itemsets[antecedent]
                if confidence < min_confidence:
                    continue
                consequent = tuple(i for i in itemset if i not in antecedent)
                sup_y = itemsets[consequent] / n_transactions
                sup_x = itemsets[antecedent] / n_transactions
                rules.append({
                    "antecedent": antecedent,
                    "consequent": consequent,
                    "support": support,
                    "confidence": confidence,
                    "lift": confidence / sup_y,
                    "leverage": support - sup_x * sup_y,
                    "conviction": float("inf") if confidence >= 1 else (1 - sup_y) / (1 - confidence),
                })
    rules.sort(key=lambda r: (-r["lift"], -r["confidence"]))
    return rules
