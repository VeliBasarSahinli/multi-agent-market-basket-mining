"""Code-enforced rule "the numbers must come from the tools, not from the LLM".

The reports of the task agents and the results in the final answer are written by code (agents/task_reports.py,
agents/final_results.py); sentences of the LLM with a number in them are left out there: has_number(), sentences().

Only a request without results ("how many rows are left?") is answered by the main agent's LLM itself. Then this is
a smolagents `final_answer_check`: every number must appear in a tool result of this session (or in an error of a tool
in this request, or in the user's messages). Rounding and percentages are accepted (0.0355 may be written as 3.55 % or 3.6 %).
If the check fails, the agent gets the list of unsupported numbers and must rewrite its answer once.
If the rewrite still contains them, the answer is let through (so the workflow does not hang) but marked:
`agent._unverified_numbers` is set, and Orchestrator.handle adds a visible warning to the answer.
"""
from __future__ import annotations

import re

from .context import current

# 15,818  /  19 673 (narrow no-break space)  /  0.0355  /  95
NUMBER = re.compile(r"\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
ALWAYS_OK = {float(i) for i in range(0, 11)} | {25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 100.0}

# numbers written as words, and comparisons that are numbers in disguise ("twice as fast"); "three algorithms" is fine
NUMBER_WORDS = re.compile(
    r"\b(eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundreds?|"
    r"thousands?|millions?|dozens?|percent\w*|half|halves|halved|twice|doubl\w+|tripl\w+|thirds?|quarters?|\w{3,}fold|"
    r"times\s+(?:as|the|more|less|fewer|faster|slower|higher|lower|larger|smaller|better)|"
    r"yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan|yüz|bin|yüzde|yarı\w*|kat)\b", re.IGNORECASE)
# a sentence ends at . ! ? + space, but not after "vs." / "approx." / "e.g." ...
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bvs\.)(?<!approx\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bmin\.)(?<!\bmax\.)\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s]


def has_number(text: str) -> bool:
    return bool(re.search(r"\d", text) or NUMBER_WORDS.search(text))


def numbers_in(text: str) -> list[tuple[float, int]]:
    """(value, number of decimals) of every number written in `text`."""
    out = []
    for m in NUMBER.finditer(text):
        s = re.sub(r"[,   ]", "", m.group())
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


def _collect(obj, values: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        values.add(float(obj))
        if 0 < obj < 1:
            values.add(1 - float(obj))          # e.g. test_fraction 0.2 -> "80 % training"
    elif isinstance(obj, str):
        values.update(v for v, _ in numbers_in(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect(k, values)
            _collect(v, values)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, values)


def _supported(x: float, decimals: int, allowed: set[float]) -> bool:
    if x in ALWAYS_OK or x in allowed:
        return True
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9   # x is a rounded copy of a tool value
    for a in allowed:
        for candidate in (a, a * 100):          # value or percentage
            if abs(candidate - x) <= tolerance:
                return True
    return False


def unsupported_numbers(answer: str, sources: list) -> list[str]:
    allowed: set[float] = set()
    for s in sources:
        _collect(s, allowed)
    return sorted({f"{x:g}" for x, d in numbers_in(answer) if not _supported(x, d, allowed)})


def numbers_come_from_tools(final_answer, memory, agent=None) -> bool:
    ctx = current()
    name = getattr(agent, "name", "") or ""
    # the whole session: an agent that runs twice (outlier detect / apply) must not lose its first results
    sources = list(ctx.tool_history) + ctx.tool_errors       # an error may name a limit: "use >= 0.002"
    sources += [e.text for e in ctx.events.events if e.kind in ("chat_user", "answer")]
    bad = unsupported_numbers(str(final_answer), sources)
    if not bad:
        return True
    if getattr(agent, "_number_check_failed", False):
        # second attempt still has unknown numbers: let it through, but mark it (see the module docstring)
        ctx.events.emit("error", name, f"answer still contains numbers not found in tool results: {bad}")
        agent._unverified_numbers = bad
        return True
    agent._number_check_failed = True
    ctx.events.emit("info", name, f"number check: {bad} not found in any tool result, answer rejected")
    raise ValueError(f"these numbers do not appear in any tool result: {bad}. Rewrite the final answer using "
                     "only numbers copied exactly from the tool results.")
