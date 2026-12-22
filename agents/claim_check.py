"""Code-enforced rule for the words of the LLM: a claim which algorithm was the fastest or the slowest, or used the least
or the most memory, must agree with the tool results; otherwise the sentence is not shown (agents/final_results.own_words).

Live round of 6 December 2026: "Eclat completing the fastest, Apriori next, and FP-Growth the slowest" stood above a table
in which Apriori was the slowest (0.3428 s against 0.3293 s), and "Eclat was the fastest ..., while apriori ran fastest"
in another report. Claims in words that are not about one algorithm ("all produced the same rules") are not checked."""
from __future__ import annotations

import re

NAME = r"(?:apriori|eclat|fp[\s‑-]?growth)"
NAMES = re.compile(rf"\b({NAME})\b", re.IGNORECASE)
# "Apriori and FP-Growth were the slowest" is about both together: no claim about one algorithm
GROUP = re.compile(rf"\b{NAME}(?:\s*,\s*{NAME})*\s*(?:,\s*)?(?:and|or|&)\s+{NAME}\b", re.IGNORECASE)
# (pattern, measure, best or worst): superlatives only ("faster", "more memory" compare two, not all three algorithms).
# "most memory-efficient" is checked before "most memory".
CLAIMS = [
    (r"(?<!second )(?<!second-)\b(fastest|quickest)\b|\bshortest (?:run)?time\b", "runtime_seconds", min),
    (r"(?<!second )(?<!second-)\bslowest\b|\btook the longest\b|\blongest (?:run)?time\b", "runtime_seconds", max),
    (r"\b(least|lowest|smallest)\s+memory\b|\bmost\s+memory[\s‑-]?efficient\b|\bleanest\b", "peak_memory_mb", min),
    (r"\b(most|highest|largest)\s+memory\b(?![\s‑-]?efficien)|\bmemory[\s‑-]heaviest\b", "peak_memory_mb", max),
]
CLAUSE = re.compile(r"[,;:]|\s(?:while|whereas|but|and|followed by)\s", re.IGNORECASE)


def _key(name: str) -> str:
    return re.sub(r"[\s‑-]", "", name.lower())


def claims_hold(sentence: str, results: list[dict]) -> bool:
    """False if the sentence calls an algorithm the fastest / slowest / leanest / most memory-hungry and a result says
    otherwise. Sentences without such a claim hold."""
    subject = None
    for clause in CLAUSE.split(GROUP.sub(" several algorithms ", sentence)):
        named = {_key(m) for m in NAMES.findall(clause)}
        if len(named) == 1:
            subject = next(iter(named))
        elif len(named) > 1 or "several algorithms" in clause:
            subject = None
        if subject is None:
            continue
        for pattern, measure, pick in CLAIMS:
            if re.search(pattern, clause, re.IGNORECASE):
                for r in results:
                    values = {a: v.get(measure) for a, v in r.get("algorithms", {}).items() if v.get(measure) is not None}
                    if subject in values and len(values) > 1 and values[subject] != pick(values.values()):
                        return False
                break
    return True
