"""The three frequent-itemset algorithms compared in this project.

All three have the same signature

    algorithm(transactions: list[list[int]], min_count: int, max_len: int | None) -> {itemset: count}

so they run on exactly the same input and are measured under identical conditions.
They are exact algorithms: for the same input they must return the same itemsets;
they differ in data layout, search strategy, runtime and memory.
"""
from .apriori import apriori
from .eclat import eclat
from .fpgrowth import fpgrowth
from .rules import generate_rules

ALGORITHMS = {
    "apriori": apriori,     # Algorithm 1 – baseline: breadth-first, horizontal layout, candidate generation
    "eclat": eclat,         # Algorithm 2 – alternative: depth-first, vertical layout (tid-set intersections)
    "fpgrowth": fpgrowth,   # Algorithm 3 – advanced: pattern growth on a compressed prefix tree, no candidates
}

__all__ = ["ALGORITHMS", "apriori", "eclat", "fpgrowth", "generate_rules"]
