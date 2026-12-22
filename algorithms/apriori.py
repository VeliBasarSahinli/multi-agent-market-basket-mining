"""Algorithm 1 (baseline): Apriori  — Agrawal & Srikant, 1994.

Idea
----
Breadth-first, level-wise search over a *horizontal* data layout
(each transaction is a list of items).

    level 1:  count every single item, keep the frequent ones (L1)
    level k:  1. JOIN    two frequent (k-1)-itemsets that share their first k-2 items -> candidate
              2. PRUNE   drop a candidate if one of its (k-1)-subsets is not frequent
                         (Apriori property: every subset of a frequent itemset is frequent)
              3. COUNT   scan all transactions once and count the remaining candidates
              4. keep candidates with count >= min_count  -> Lk
    stop when Lk is empty.

Complexity: one full database scan per level; the number of candidates can grow
combinatorially (for k=2 it is |L1|*(|L1|-1)/2), which is why Apriori is the slowest
of the three algorithms on dense data and low minimum support.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import comb

Itemset = tuple[int, ...]


def apriori(transactions: list[list[int]], min_count: int, max_len: int | None = None) -> dict[Itemset, int]:
    """Return every frequent itemset (sorted tuple of item ids) with its support count."""
    # ---- level 1 -------------------------------------------------------
    item_counts = Counter(item for t in transactions for item in set(t))
    current = {(item,): c for item, c in item_counts.items() if c >= min_count}
    frequent: dict[Itemset, int] = dict(current)

    # Keep only frequent items inside each transaction (infrequent items can never be
    # part of a frequent itemset) and store transactions as sorted tuples.
    keep = {item for (item,) in current}
    txs = [tuple(sorted({i for i in t if i in keep})) for t in transactions]
    txs = [t for t in txs if len(t) >= 2]

    k = 2
    while current and txs and (max_len is None or k <= max_len):
        candidates = _generate_candidates(sorted(current), k)
        if not candidates:
            break

        # ---- count candidates with one scan over the transactions ------
        counts = dict.fromkeys(candidates, 0)
        n_cand = len(candidates)
        for t in txs:
            if len(t) < k:
                continue
            if comb(len(t), k) <= n_cand:
                # short transaction: enumerate its k-subsets and look them up
                for subset in combinations(t, k):
                    if subset in counts:
                        counts[subset] += 1
            else:
                # long transaction: cheaper to test every candidate against it
                t_set = set(t)
                for cand in candidates:
                    if all(i in t_set for i in cand):
                        counts[cand] += 1

        current = {c: n for c, n in counts.items() if n >= min_count}
        frequent.update(current)

        # Transaction trimming: an item that is in no frequent k-itemset cannot be
        # in a frequent (k+1)-itemset, so it can be dropped from the transactions.
        alive = {i for c in current for i in c}
        txs = [tt for tt in (tuple(i for i in t if i in alive) for t in txs) if len(tt) > k]
        k += 1

    return frequent


def _generate_candidates(prev_level: list[Itemset], k: int) -> list[Itemset]:
    """JOIN + PRUNE step: build candidate k-itemsets from the frequent (k-1)-itemsets."""
    prev_set = set(prev_level)
    by_prefix: dict[Itemset, list[int]] = defaultdict(list)
    for itemset in prev_level:                      # prev_level is sorted
        by_prefix[itemset[:-1]].append(itemset[-1])

    candidates = []
    for prefix, last_items in by_prefix.items():
        for a, b in combinations(last_items, 2):    # a < b because the list is sorted
            cand = prefix + (a, b)
            # prune: all (k-1)-subsets must be frequent (the two "parents" are by construction)
            if k <= 2 or all(cand[:i] + cand[i + 1:] in prev_set for i in range(k - 2)):
                candidates.append(cand)
    return candidates
