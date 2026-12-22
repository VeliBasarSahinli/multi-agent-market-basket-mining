"""Code-enforced rule "the task agents work with the parameters the user approved".

The LLM writes the instructions of the task agents and the arguments of the tools, so it can change a parameter by
mistake (live test of 1 December 2026: the approved plan said test_fraction=0.2, the tool was called with 0.5 and
every later number was silently different). Before a tool runs, each parameter value must be
  1. a value the user names for this parameter in the current request, if that came after the plan (follow-ups), else
  2. the value written in the approved plan (name=value), or a value the user named in an earlier follow-up, or
  3. if the plan does not name the parameter: its default (core/config.py) or a value the user named.
Otherwise the tool call is refused, with the approved value in the error message, and the agent calls it again.
(Should the user really want the other value, the main agent can get a new plan with it approved.)
"""
from __future__ import annotations

import re

from core.config import DEFAULTS

from .context import current

# argument of a tool -> key in core.config.DEFAULTS
KEYS = {"sample_fraction": "sample_fraction", "test_fraction": "test_fraction", "seed": "seed",
        "min_basket_size": "min_basket_size", "method": "outlier_method", "k": "outlier_k",
        "min_support": "min_support", "min_confidence": "min_confidence", "max_len": "max_len", "repeats": "repeats"}
# the words a sentence uses for a parameter (English and Turkish)
WORDS = {"min_support": r"support|destek", "min_confidence": r"confidence|güven|guven",
         "sample_fraction": r"sampl\w*|örnek\w*|ornek\w*",
         "test_fraction": r"test\w*|hold-?\s?out|split", "outlier_k": r"\bk\b|iqr|z-?score\w*",
         "min_basket_size": r"basket size|sepet boyut\w*", "max_len": r"max\w*[ _]len\w*|length|uzunlu\w*",
         "repeats": r"\brepeats\b|\btimes\b|\bkez\b|\bkere\b", "seed": r"\bseed\b"}
# "10% of the invoices" is a sample, but "30% of the invoices as hold-out" is not: used only without a word above
WEAK_WORDS = {"sample_fraction": r"invoices|fatura\w*|of the data\w*"}
_CLAUSE = re.compile(r"(?<!\d),|,(?!\d)|;|\.\s|\n|\band\b|\bwith\b|\bve\b|\bile\b", re.IGNORECASE)
FRACTIONS = {"min_support", "min_confidence", "sample_fraction", "test_fraction"}      # the others are plain numbers
MAX_DISTANCE = {True: 40, False: 10}             # characters between a number and its word (fractions / plain numbers)
_NUMBER = re.compile(r"(?<![\w.,])(%\s?|yüzde\s+)?(\d+(?:[.,]\d+)?)(\s?%|\s+percent)?", re.IGNORECASE)
_LIST_NUMBER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)      # "4. Outlier detection" in a plan


def _number(text: str) -> float:
    if re.fullmatch(r"\d+,\d{3}", text):         # 1,000
        return float(text.replace(",", ""))
    return float(text.replace(",", "."))         # 0,5


def plan_values(plan: str) -> dict:
    """The name=value pairs of a plan text, by DEFAULTS key ("default" counts as the default value)."""
    values = {}
    for arg, key in KEYS.items():
        names = arg if arg == key else f"{arg}|{key}"
        m = re.search(rf"(?<!\w)(?:{names})\s*[=:]\s*([\w.%]+)", plan, re.IGNORECASE)
        raw = m.group(1).rstrip(".").lower() if m else ""
        if raw == "default":
            values[key] = DEFAULTS[key]
        elif raw in ("none", "no"):
            values[key] = None
        elif re.fullmatch(r"\d+(?:\.\d+)?%?", raw):
            values[key] = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
        elif raw and key == "outlier_method":
            values[key] = raw
    if values.get("max_len") == 0:               # 0 = no limit
        values["max_len"] = None
    return values


def mentions(key: str, text: str) -> set:
    """Values a text names for a parameter: name=value, or a number next to the parameter's word. A number belongs to
    the parameter word closest to it, and must be possible for it ("top 10 rules by confidence" names no confidence)."""
    if key == "outlier_method":
        return {m for m, rx in (("iqr", r"\biqr\b"), ("zscore_log", r"z-?score")) if re.search(rx, text, re.IGNORECASE)}
    written = plan_values(text)
    found = {written[key]} if key in written else set()
    fraction = key in FRACTIONS
    text = _LIST_NUMBER.sub(" ", text)
    strong, weak = ([(k, m.start(), m.end()) for k, rx in table.items() for m in re.finditer(rx, text, re.IGNORECASE)]
                    for table in (WORDS, WEAK_WORDS))
    cuts = [0] + [m.start() for m in _CLAUSE.finditer(text)] + [len(text) + 1]
    for m in _NUMBER.finditer(text):
        percent = bool(m.group(1) or m.group(3))
        x = _number(m.group(2)) / (100 if percent else 1)
        if (percent and not fraction) or (fraction and not (0 < x < 1 or percent and x == 1)):
            continue
        left = max(c for c in cuts if c <= m.start())
        right = min(c for c in cuts if c > m.start())
        clause = [[w for w in words if left <= w[1] < right] for words in (strong, weak)]
        distance: dict[str, int] = {}
        for k, start, end in clause[0] or clause[1] or strong or weak:    # words of its own clause first
            d = max(0, start - m.end(), m.start() - end)
            distance[k] = min(d, distance.get(k, d))
        if not distance:                         # no parameter word at all: "try 0.5% instead"
            found.add(x)
        elif distance.get(key) == min(distance.values()) and distance[key] <= MAX_DISTANCE[fraction]:
            found.add(x)
    return found


def _same(a, b) -> bool:
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
    return abs(float(a) - float(b)) < 1e-9 if numbers else a == b


def _in(value, values) -> bool:
    return any(_same(value, v) for v in values)


class NotApproved(ValueError):
    """A tool was called with a value the user did not approve (the message repeats the LLM's value)."""


def check_parameters(values: dict) -> None:
    """Raise NotApproved if a tool is called with values the user did not approve (see the module docstring)."""
    ctx = current()
    if ctx.approved_plan is None:                # no workflow in this session (unit tests)
        return
    plan, at = ctx.approved_plan["text"], ctx.approved_plan["at"]
    in_plan = plan_values(plan)
    said = [(i, e.kind, e.text) for i, e in enumerate(ctx.events.events) if e.kind in ("chat_user", "answer")]
    request_at = max((i for i, kind, _ in said if kind == "chat_user"), default=0)
    now = [t for i, _, t in said if i >= max(at, request_at)]        # the current request, if it came after the plan
    after = [t for i, _, t in said if i >= at]
    everything = [t for _, _, t in said] + [plan]

    refused = []
    for arg, value in values.items():
        if arg == "country":
            if value and not _country_mentioned(value, everything):
                refused.append(f"country={value!r} (the user did not ask for a country filter: leave country empty)")
            continue
        key = KEYS[arg]
        wanted = set().union(*(mentions(key, t) for t in now if _has_word(key, t)))
        approved = in_plan.get(key, DEFAULTS[key])
        if wanted:
            ok, approved = _in(value, wanted), sorted(wanted, key=str)[0] if len(wanted) == 1 else sorted(wanted, key=str)
        else:
            texts = after if key in in_plan else everything
            ok = _same(value, approved) or _in(value, set().union(*(mentions(key, t) for t in texts)))
        if not ok:
            refused.append(f"{arg}={value} (approved: {approved})")
    if refused:
        raise NotApproved("these values are not what the user approved: " + "; ".join(refused) + ". Call the tool "
                          "again with the approved values (another value needs a new plan approved by the user).")


def _has_word(key: str, text: str) -> bool:
    return key == "outlier_method" or any(re.search(table[key], text, re.IGNORECASE)
                                          for table in (WORDS, WEAK_WORDS) if key in table)


def _country_mentioned(country: str, texts: list[str]) -> bool:
    names = [country] + (["uk", "britain", "england", "ingiltere", "birleşik krallık"]
                         if country.lower() == "united kingdom" else [])
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", t, re.IGNORECASE) for n in names for t in texts)
