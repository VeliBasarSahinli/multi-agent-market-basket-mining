"""Code-enforced rule "the results in the final answer come from the tools" (the main agent produces
the final result summary, but the numbers in it come from the tools, not from the LLM). Used by Orchestrator.handle.

Live tests of 1 and 2 December 2026: every number of the LLM's summaries existed in a tool result, but some had the
wrong label ("371 of 395 baskets" as hit rate, "on the 395 test baskets ... 47 cases" for 47 of 371, "the top-10 rules
have median lift 12.3" for the median of all rules), and twice the "summary" was a leaked thought without results.
So if Algorithm Execution or Evaluation ran for the current request, the answer has two parts:
  1. own_words()     : the LLM's comment, without every sentence that has a number in it
  2. results_block() : the results with all their numbers, written here from the tool results
Without results (e.g. "run only the first two agents") the LLM's answer is shown as it is, after the number check.
"""
from __future__ import annotations

import json
import re

from core.llm import is_leaked_thought

from .claim_check import claims_hold
from .context import current
from .number_check import has_number, numbers_come_from_tools, sentences

DETAILS = "Details: Results & Analysis screen."
MAX_SENTENCES = 3                  # the prompts ask for one to three sentences; once the model wrote its summary twice
_PLACEHOLDER = re.compile(r"\[[^\]]+\]|<[a-z][^<>]*>|\{[^}]*\}", re.IGNORECASE)
_PREFIX = re.compile(r"^[^\w{]*(?:final[_ ])?(?:answer|report)[^\w{:]*:[^\w{]*", re.IGNORECASE)       # "answer: The algorithms ran ..."
_FILE = re.compile(r"\b0\d_\w+(?:\.\w+)?")                                              # the 04 of "04_outliers.json"
# how big a difference is can only be seen in the numbers of the tools ("slightly" was said about a factor of 13)
_HOW_MUCH = re.compile(r"\b(?:slightly|somewhat|marginally|moderately|notably|noticeably|significantly|substantially|"
                       r"considerably|dramatically|drastically|markedly|a bit|a little|much|far|way)\s+"
                       r"(?=(?:more|less|fewer|higher|lower|faster|slower|larger|smaller|bigger|greater|better|worse|"
                       r"quicker|shorter|longer)\b)", re.IGNORECASE)
LABEL = {"apriori": "Apriori", "eclat": "Eclat", "fpgrowth": "FP-Growth"}


# ------------------------------------------------------------------ which results
def request_results() -> list[dict]:
    """The results of the CURRENT request: every evaluation, and a mining run that was not evaluated (yet).
    An earlier request's results never count. Two runs with the same parameters: only the last one."""
    ctx = current()
    found: dict[str, dict] = {}
    mined = None
    for r in ctx.tool_history[ctx.history_at:]:
        if r["tool"] == "run_algorithms":
            mined = r["result"]
        elif r["tool"] == "evaluate_results":
            found.pop(_key(r["result"]), None)
            found[_key(r["result"])] = r["result"]
            mined = None
        elif r["tool"] != "preview_table":
            mined = None                          # the data changed: these itemsets are not up to date any more
    if mined:
        found.pop(_key(mined), None)
        found[_key(mined)] = mined
    return list(found.values())


def _key(r: dict) -> str:
    return json.dumps([r["parameters"], r["transactions"], sorted(r["algorithms"])])


# ------------------------------------------------------------------ the results in words
def _label(a: str) -> str:
    return LABEL.get(a, a)


def _or_dash(x, text: str) -> str:
    return "–" if x is None else text.format(x)


def _parameters(r: dict) -> str:
    p = r["parameters"]
    out = f"min support {p['min_support'] * 100:g}%, min confidence {p['min_confidence']:g}"
    out += f", itemsets of at most {p['max_len']} items" if p.get("max_len") else ""
    return out + (f", runtime = median of {p['repeats']} runs" if (p.get("repeats") or 1) > 1 else "")


def _same_for_all(values: dict[str, str]) -> list[tuple[str, str]]:
    """[("all algorithms", text)] if the text is the same for every algorithm, else one pair per algorithm."""
    if len(set(values.values())) == 1 and len(values) > 1:
        return [("all algorithms", next(iter(values.values())))]
    return [(_label(a), v) for a, v in values.items()]


def _rules_text(v: dict) -> str:
    q = v["rule_quality"]
    if not v["rules"]:
        return "no rules found"
    return (f"mean confidence {q['mean_confidence']}, median lift {q['median_lift']}, highest lift {q['max_lift']} "
            f"(over all {v['rules']:,} rules)")


def _holdout_text(v: dict) -> str:
    h = v["holdout"]
    out = f"hit rate@5 {h['hit_rate_at_5'] * 100:.2f}% ({h['hit_rate_result']})"
    if h.get("mean_test_confidence") is not None:
        out += (f"; mean confidence on the hold-out baskets {h['mean_test_confidence']} "
                f"(over the {h['rules_evaluated']:,} rules whose left side occurs there)")
    return out


def results_block(r: dict) -> str:
    """One result (of run_algorithms or evaluate_results) as Markdown. Every number stands next to its label."""
    algos = r["algorithms"]
    lines = [f"**Results (from the tools)** · {_parameters(r)} · mined on {r['transactions']:,} training baskets", "",
             "| Algorithm | Frequent itemsets | Rules | Runtime (s) | Peak memory (MB) |", "|---|---|---|---|---|"]
    lines += [f"| {_label(a)} | {v['frequent_itemsets']:,} | {v['rules']:,} | {v['runtime_seconds']} | "
              f"{_or_dash(v['peak_memory_mb'], '{}')} |" for a, v in algos.items()]
    lines.append("")

    if len(algos) > 1:
        identical = r.get("all_algorithms_identical_output")       # None: mining result, not compared yet
        if identical is not None:
            lines.append("- Itemsets: all algorithms found exactly the same itemsets." if identical else
                         "- Itemsets: the algorithms did NOT find the same itemsets.")
        by_time = sorted(algos, key=lambda a: algos[a]["runtime_seconds"])
        text = f"- Fastest: {_label(by_time[0])} ({algos[by_time[0]]['runtime_seconds']} s), slowest: " \
               f"{_label(by_time[-1])} ({algos[by_time[-1]]['runtime_seconds']} s)."
        with_memory = [a for a in algos if algos[a]["peak_memory_mb"] is not None]
        if with_memory:
            least = min(with_memory, key=lambda a: algos[a]["peak_memory_mb"])
            text += f" Lowest memory: {_label(least)} ({algos[least]['peak_memory_mb']} MB)."
        lines.append(text)
    test = r.get("runtime_significance")                           # only with repeats >= 5
    if test and test["p_value"] == test["p_value"]:                # (not NaN: all runtimes equal)
        p = "< 0.0001" if test["p_value"] < 0.0001 else f"= {test['p_value']:.4f}"
        lines.append(f"- Runtime differences: {'' if test['significant_at_0.05'] else 'not '}significant at the 0.05 "
                     f"level ({test['test']}: statistic {test['statistic']}, p {p}).")
    if "holdout_baskets" in r:                                     # a result of evaluate_results
        lines += [f"- Rules ({who}): {text}." for who, text in
                  _same_for_all({a: _rules_text(v) for a, v in algos.items()})]
        if r["holdout_baskets"]:
            lines += [f"- Hold-out test ({who}; {r['holdout_baskets']:,} hold-out baskets in total): {text}."
                      for who, text in _same_for_all({a: _holdout_text(v) for a, v in algos.items()})]
        else:
            lines.append("- Hold-out test: no hold-out baskets.")
    return "\n".join(lines)


def results_line(r: dict) -> str:
    """The same in one line, for the main agent's summary of earlier requests."""
    algos = {a: f"{v['frequent_itemsets']} itemsets, {v['rules']} rules, {v['runtime_seconds']} s, "
                f"{v['peak_memory_mb']} MB" for a, v in r["algorithms"].items()}
    text = f"{_parameters(r)}, {r['transactions']} training baskets: " + "; ".join(f"{_label(a)} {t}" for a, t in algos.items())
    if r.get("holdout_baskets"):
        text += "; " + "; ".join(f"hold-out {who}: {t}" for who, t in
                                 _same_for_all({a: _holdout_text(v) for a, v in r["algorithms"].items()}))
    return text


# ------------------------------------------------------------------ the words of the LLM
def _unwrap(text: str) -> str:
    """The text in 'answer: ...' or 'final_answer: {"answer": "..."}' (a tool call the LLM wrote as plain text)."""
    text = _PREFIX.sub("", text.strip()).strip()
    call = re.fullmatch(r"final_answer\s*\((.*)\)", text, re.DOTALL)            # final_answer({"answer": "..."})
    text = call.group(1).strip() if call else text
    if text.startswith("{") and text.endswith("}"):
        try:
            values = list(json.loads(text, strict=False).items())
        except json.JSONDecodeError:
            return text
        if len(values) == 1 and values[0][0] in ("answer", "report", "final_answer") and isinstance(values[0][1], str):
            return values[0][1]
    return text


def own_words(answer: str, results: list[dict] = ()) -> str:
    """The sentences of the LLM's text that may be shown next to the results: no numbers, no placeholders for numbers
    ("[outlier count]"), no headings and tables, no thoughts of the model, no claim how big a difference is, no claim
    about the fastest / slowest / leanest algorithm that the results contradict, and at most three sentences."""
    shown = []
    text = re.sub(r"(?<=[a-z][.!?])(?=[A-Z][a-z])", " ", _unwrap(answer))      # "... the methods.The data were ..."
    for line in text.splitlines():
        line = re.sub(r"^([-*•+]|\d+[.)])\s+", "", line.strip())
        if line.startswith(("|", "#", ">", "{", "}", '"')):
            continue
        for s in sentences(line):
            s = re.sub(r"\*\*|__", "", s).strip()
            if re.search(r"[.!?][)\"'”’*_]*$", s) and not has_number(_FILE.sub("", s)) and not _PLACEHOLDER.search(s) \
                    and not is_leaked_thought(s) and claims_hold(s, results):
                shown.append(_HOW_MUCH.sub("", s))
    return " ".join(shown[:MAX_SENTENCES])


def final_answer(answer: str, results: list[dict]) -> str:
    return "\n\n".join(filter(None, [own_words(answer, results)] + [results_block(r) for r in results] + [DETAILS]))


def numbers_are_checked(final_answer, memory, agent=None) -> bool:
    """smolagents final_answer_check of the main agent. With results no number of the LLM is shown: nothing to check."""
    return bool(request_results()) or numbers_come_from_tools(final_answer, memory, agent=agent)
