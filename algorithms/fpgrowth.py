"""Algorithm 3 (advanced): FP-Growth  — Han, Pei & Yin, 2000.

Idea
----
Pattern growth WITHOUT candidate generation.

    1. one scan: count items, keep the frequent ones, sort them by descending frequency
    2. second scan: insert every transaction (frequent items only, in that order) into a
       prefix tree, the FP-tree. Transactions that share a prefix share tree nodes, so
       the tree is a compressed copy of the database. A header table links all nodes
       of the same item.
    3. mining, recursively, for every item `a` (least frequent first):
         - support(suffix ∪ {a}) = sum of the counts of a's nodes
         - collect the prefix paths that lead to a's nodes   (conditional pattern base)
         - build a small FP-tree from them                    (conditional FP-tree)
         - mine that tree with suffix ∪ {a}

Complexity: only two database scans; the cost moves into building and walking
(conditional) trees. Usually much faster than Apriori when there are many frequent
patterns, at the price of a more complex data structure that has to fit in memory.
"""
from __future__ import annotations

from collections import Counter, defaultdict

Itemset = tuple[int, ...]


class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item: int | None, parent: "_Node | None"):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children: dict[int, _Node] = {}


def _build_tree(weighted_paths, min_count: int):
    """Build an FP-tree from (items, count) pairs. Returns (header table, item supports)."""
    weighted_paths = list(weighted_paths)
    support: Counter = Counter()
    for items, count in weighted_paths:
        for item in items:
            support[item] += count
    frequent = {i: s for i, s in support.items() if s >= min_count}
    if not frequent:
        return {}, {}

    rank = {item: r for r, item in enumerate(sorted(frequent, key=lambda i: (-frequent[i], i)))}
    root = _Node(None, None)
    header: dict[int, list[_Node]] = defaultdict(list)       # item -> all nodes of that item
    for items, count in weighted_paths:
        node = root
        for item in sorted((i for i in items if i in frequent), key=rank.__getitem__):
            child = node.children.get(item)
            if child is None:
                child = _Node(item, node)
                node.children[item] = child
                header[item].append(child)
            child.count += count
            node = child
    return header, frequent


def fpgrowth(transactions: list[list[int]], min_count: int, max_len: int | None = None) -> dict[Itemset, int]:
    """Return every frequent itemset (sorted tuple of item ids) with its support count."""
    frequent: dict[Itemset, int] = {}
    header, supports = _build_tree(((set(t), 1) for t in transactions), min_count)
    _mine(header, supports, (), min_count, max_len, frequent)
    return frequent


def _mine(header, supports, suffix: Itemset, min_count: int, max_len, out: dict) -> None:
    # least frequent items first (they have the shortest prefix paths)
    for item in sorted(supports, key=lambda i: (supports[i], i)):
        itemset = suffix + (item,)
        out[tuple(sorted(itemset))] = supports[item]
        if max_len is not None and len(itemset) >= max_len:
            continue
        # conditional pattern base: prefix path of every node of `item`, weighted by its count
        base = []
        for node in header[item]:
            path = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                base.append((path, node.count))
        if not base:
            continue
        cond_header, cond_supports = _build_tree(base, min_count)
        if cond_supports:
            _mine(cond_header, cond_supports, itemset, min_count, max_len, out)
