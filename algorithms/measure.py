"""Runs and measures one algorithm in its own fresh Python process.

Identical conditions for every algorithm: nothing else runs in the process that is measured. (In one process with the GUI,
the screen refresh competes with the algorithm for the interpreter: Eclat took 0.21 s instead of 0.10 s.)

    measure(...)   called by tools/mining.py; the child process gets the job as pickle on stdin and answers on stdout
"""
from __future__ import annotations

import gc
import pickle
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# print() in an algorithm (a quick change often adds one) goes to stderr and cannot get into the result
CHILD = ("import sys; out, sys.stdout = sys.stdout.buffer, sys.stderr; sys.path.insert(0, sys.argv[1]); "
         "from algorithms.measure import child; child(out)")


def measure(name: str, transactions: list[list[int]], min_count: int, max_len: int | None, repeats: int,
            memory: bool = True) -> dict:
    """{"itemsets": {itemset: count}, "runtimes": [seconds, ...], "peak_memory_mb": float | None}"""
    job = pickle.dumps((name, transactions, min_count, max_len, repeats, memory))
    child = subprocess.run([sys.executable, "-c", CHILD, str(ROOT)], input=job, capture_output=True, cwd=ROOT)
    printed = child.stderr.decode(errors="replace")
    if printed:
        print(printed, end="", file=sys.stderr)          # what the algorithm printed, or its error: in the terminal
    if child.returncode:
        lines = printed.strip().splitlines() or [f"exit code {child.returncode}"]
        raise RuntimeError(f"{name} failed: {lines[-1]}")
    return pickle.loads(child.stdout)


def _run(name, transactions, min_count, max_len, repeats, memory) -> dict:
    from algorithms import ALGORITHMS
    mine = ALGORITHMS[name]
    runtimes = []
    for _ in range(max(1, repeats)):
        gc.collect()
        start = time.perf_counter()
        itemsets = mine(transactions, min_count, max_len)
        runtimes.append(time.perf_counter() - start)
    peak_mb = None
    if memory:                                     # separate run: tracemalloc slows Python down
        gc.collect()
        tracemalloc.start()
        mine(transactions, min_count, max_len)
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    return {"itemsets": itemsets, "runtimes": runtimes, "peak_memory_mb": peak_mb}


def child(out) -> None:
    out.write(pickle.dumps(_run(*pickle.loads(sys.stdin.buffer.read()))))
