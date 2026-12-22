"""Correctness tests: the three algorithms must return exactly the same itemsets as a
brute-force count and as mlxtend's reference implementation.

Run:  python -m pytest -q
"""
import random
from itertools import combinations

import pandas as pd
import pytest
from mlxtend.frequent_patterns import fpgrowth as mlx_fpgrowth

from algorithms import ALGORITHMS, generate_rules
from algorithms.measure import measure


def brute_force(transactions, min_count, max_len=None):
    items = sorted({i for t in transactions for i in t})
    sets = [set(t) for t in transactions]
    out = {}
    for k in range(1, (max_len or len(items)) + 1):
        found = False
        for cand in combinations(items, k):
            c = sum(1 for s in sets if s.issuperset(cand))
            if c >= min_count:
                out[cand] = c
                found = True
        if not found:
            break
    return out


def random_transactions(seed, n=200, n_items=12, max_size=7):
    rng = random.Random(seed)
    return [rng.sample(range(n_items), rng.randint(1, max_size)) for _ in range(n)]


TEXTBOOK = [[1, 2, 5], [2, 4], [2, 3], [1, 2, 4], [1, 3], [2, 3], [1, 3], [1, 2, 3, 5], [1, 2, 3]]


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_textbook_example(name):
    # Han & Kamber's classic example with min support count 2
    assert ALGORITHMS[name](TEXTBOOK, 2) == brute_force(TEXTBOOK, 2)


@pytest.mark.parametrize("name", list(ALGORITHMS))
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("min_count", [5, 15, 40])
def test_matches_brute_force(name, seed, min_count):
    tx = random_transactions(seed)
    assert ALGORITHMS[name](tx, min_count) == brute_force(tx, min_count)


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_max_len(name):
    tx = random_transactions(7)
    assert ALGORITHMS[name](tx, 10, max_len=2) == brute_force(tx, 10, max_len=2)


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_matches_mlxtend(name):
    tx = random_transactions(11, n=500, n_items=25, max_size=10)
    items = sorted({i for t in tx for i in t})
    onehot = pd.DataFrame([[i in set(t) for i in items] for t in tx], columns=items)
    ref = mlx_fpgrowth(onehot, min_support=20 / len(tx), use_colnames=True)
    expected = {tuple(sorted(s)): round(sup * len(tx)) for s, sup in zip(ref["itemsets"], ref["support"])}
    assert ALGORITHMS[name](tx, 20) == expected


def test_rules_metrics():
    itemsets = brute_force(TEXTBOOK, 2)
    rules = generate_rules(itemsets, len(TEXTBOOK), min_confidence=0.5)
    r = next(r for r in rules if r["antecedent"] == (5,) and r["consequent"] == (1, 2))
    assert r["support"] == pytest.approx(2 / 9)
    assert r["confidence"] == pytest.approx(1.0)
    assert r["lift"] == pytest.approx(1.0 / (4 / 9))


# ------------------------------------------------------------------ measuring in a separate process
@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_measured_result_is_the_result_of_the_algorithm(name):
    r = measure(name, TEXTBOOK, 2, None, repeats=3)
    assert r["itemsets"] == ALGORITHMS[name](TEXTBOOK, 2) and list(r["itemsets"]) == list(ALGORITHMS[name](TEXTBOOK, 2))
    assert len(r["runtimes"]) == 3 and min(r["runtimes"]) > 0 and r["peak_memory_mb"] > 0
    assert measure(name, TEXTBOOK, 2, 1, repeats=0, memory=False)["peak_memory_mb"] is None
    assert set(measure(name, TEXTBOOK, 2, 1, repeats=1, memory=False)["itemsets"]) == {
        s for s in ALGORITHMS[name](TEXTBOOK, 2) if len(s) == 1}


def test_error_in_an_algorithm_names_the_algorithm():
    with pytest.raises(RuntimeError, match="eclat failed: TypeError"):
        measure("eclat", TEXTBOOK, None, None, repeats=1)


def test_print_in_an_algorithm_does_not_break_the_result(tmp_path, monkeypatch, capsys):
    """On-the-spot changes often add a print()."""
    import shutil
    import subprocess
    import sys

    import algorithms.measure as m
    shutil.copytree(m.ROOT / "algorithms", tmp_path / "algorithms", ignore=shutil.ignore_patterns("__pycache__"))
    f = tmp_path / "algorithms" / "eclat.py"
    f.write_text(f.read_text() + "\nprint('imported', flush=True)\n")
    assert "imported" in subprocess.run([sys.executable, "-c", "import algorithms"], cwd=tmp_path, text=True,
                                        capture_output=True).stdout
    monkeypatch.setattr(m, "ROOT", tmp_path)
    assert m.measure("eclat", TEXTBOOK, 2, None, repeats=1)["itemsets"] == ALGORITHMS["eclat"](TEXTBOOK, 2)
    assert "imported" in capsys.readouterr().err                   # ... and is shown in the terminal
