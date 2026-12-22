"""Code-enforced rule "the user decides about the outliers with correct numbers" (the main agent asks
before data changes permanently). Used by ask_user for approval_key="outlier_removal".

Live test of 2 December 2026: the question was "57 baskets (2.59% of training)". Both numbers were real, but 2.59 %
belongs to the 41 training baskets. A number check cannot find that, so the LLM does not write the numbers at all:
  1. the numbers      : tools/outliers.py -> detection_summary(), computed from the workspace files
  2. the question     : the LLM's own words, without every sentence that has a number in it, and only if the question
                        asks for the REMOVAL (a "yes" to "Shall I keep them?" would delete the data)
  3. what yes / no do : one fixed line
"""
from __future__ import annotations

import re

from tools import outliers

from .number_check import has_number, sentences

DEFAULT_QUESTION = "Shall I remove them?"
YES_NO = "Yes = these baskets are removed from the data. No = all baskets are kept."

_REMOVE = re.compile(r"\b(remov|delet|exclud|drop|discard|eliminat|kald[ıi]r|sil|çıkar)", re.IGNORECASE)
# words that turn the meaning of "yes" around or offer two choices at once
_OTHER_WAY = re.compile(r"\b(keep|kept|retain|leav|preserv|never|without|skip|avoid|cancel|undo|refrain|tut|koru|kals|"
                        r"bırak|veya|yoksa)|\b(not|or|ya da)\b|n['’]t\b|\b(kald[ıi]r|sil|çıkar)m[ae]", re.IGNORECASE)
_YES_OR_NO = re.compile(r"\b(yes|no|evet|hayır)\b", re.IGNORECASE)


def own_words(question: str) -> str:
    """The part of the LLM's text that may be shown: no numbers, and a question only if "yes" means "remove"."""
    shown, asks_for_removal = [], False
    for sentence in sentences(question):
        if has_number(sentence) or _OTHER_WAY.search(sentence):
            continue
        if "?" in sentence:
            if not _REMOVE.search(sentence):
                continue                      # "Do you want to proceed?": yes to what?
            asks_for_removal = True
        elif _YES_OR_NO.search(sentence):
            continue                          # what yes and no do is said by YES_NO
        shown.append(sentence)
    if not asks_for_removal:
        shown.append(DEFAULT_QUESTION)
    return " ".join(shown)


def outlier_question(question: str) -> str:
    """The complete question for the user."""
    return f"{outliers.detection_summary()}\n\n{own_words(question)}\n\n{YES_NO}"
