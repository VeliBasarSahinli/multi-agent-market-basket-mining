"""Algorithm 2 (alternative): Eclat  — Zaki, 2000.

Idea
----
Depth-first search over a *vertical* data layout: instead of "transaction -> items"
we store "item -> set of transaction ids (tid-set)".

    support(X ∪ {y}) = | tidset(X) ∩ tidset(y) |

so the support of a bigger itemset is obtained by intersecting tid-sets; the database
is never scanned again after the vertical layout is built.

Here every tid-set is a Python int used as a bit-set (bit i = 1 if transaction i
contains the item). Intersection is `a & b` and support is `x.bit_count()`; both run
in C over machine words, which is what makes Eclat fast in practice.

Complexity: memory for one tid-set per item / per itemset on the current DFS path;
time is dominated by the intersections (|candidates| * n_transactions / 64 word ops).
Different from Apriori: no candidate generation per level, no repeated database scans.
"""
from __future__ import annotations

from collections import defaultdict

Itemset = tuple[int, ...]


def eclat(transactions: list[list[int]], min_count: int, max_len: int | None = None) -> dict[Itemset, int]:
    """Return every frequent itemset (sorted tuple of item ids) with its support count."""
    # ---- build the vertical layout: item -> tid bit-set ------------------
    tid_lists: dict[int, list[int]] = defaultdict(list)
    for tid, t in enumerate(transactions):
        for item in set(t):
            tid_lists[item].append(tid)

    items = []
    for item, tids in tid_lists.items():
        if len(tids) >= min_count:
            bits = 0
            for tid in tids:
                bits |= 1 << tid
            items.append((item, bits))
    # process items in ascending support order: keeps the equivalence classes small
    items.sort(key=lambda x: (x[1].bit_count(), x[0]))

    frequent: dict[Itemset, int] = {}

    def extend(prefix: Itemset, members: list[tuple[int, int]]) -> None:
        """DFS over one equivalence class (all itemsets that start with `prefix`)."""
        for idx, (item, bits) in enumerate(members):
            itemset = prefix + (item,)
            frequent[tuple(sorted(itemset))] = bits.bit_count()
            if max_len is not None and len(itemset) >= max_len:
                continue
            new_class = []
            for other, other_bits in members[idx + 1:]:
                inter = bits & other_bits
                if inter.bit_count() >= min_count:
                    new_class.append((other, inter))
            if new_class:
                extend(itemset, new_class)

    extend((), items)
    return frequent
