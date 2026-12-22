"""How the main agent talks to the user: terminal, GUI, or a scripted list of answers (tests).

Approval questions can be answered with the GUI buttons or in natural language
(e.g. "Yes, remove them."). A typed answer is read as one of three things:
    True  = a clear yes      ("Yes, start.", "Yes, remove them.", "evet, kaldır")
    False = a clear no       ("No", "remove=false", "never remove them", "hayır, kaldırma")
    None  = unclear or mixed ("Yes, but don't use FP-Growth", "I'm not sure", "hmm")
An unclear answer approves nothing: the main agent is told to ask again (see ask_user in main_agent.py).
"""
from __future__ import annotations

import re
import threading

# Turkish letters are folded to ASCII before matching (ı->i, ş->s, ...), so one spelling per word is enough.
YES_WORDS = {"yes", "y", "yeah", "yep", "ok", "okay", "sure", "true", "start", "go", "approve", "approved",
             "proceed", "continue", "remove", "delete",
             "evet", "tamam", "olur", "basla", "baslat", "baslayin", "onay", "onayla", "onayliyorum",
             "kaldir", "kaldirin", "sil", "silin", "devam", "tabii", "tabi", "elbette"}
NO_WORDS = {"no", "n", "nope", "false", "stop", "cancel", "keep", "reject", "rejected",
            "hayir", "iptal", "olmaz", "dur", "istemiyorum", "kaldirma", "kaldirmayin", "silme", "silmeyin",
            "baslama", "baslamayin", "onaylamiyorum", "reddet", "reddediyorum"}
# a negator turns the "yes" word right after it into a "no" ("don't remove"); before any other word it adds
# a condition ("don't use FP-Growth"), which makes a "yes" answer unclear
NEGATORS = {"not", "don't", "dont", "never", "without", "doesn't", "shouldn't", "won't"}
# words that attach a condition or a doubt: together with a "yes" the answer is unclear
UNCLEAR_WORDS = {"but", "except", "however", "only", "unless", "maybe", "perhaps", "unsure",
                 "ama", "fakat", "ancak", "yalniz", "sadece", "belki", "degilim", "bilmiyorum"}
YES_PHRASES = ("no problem", "why not", "of course", "go ahead", "sorun yok")
_TO_ASCII = str.maketrans("ışğüöçâî", "isguocai")
_KEY_VALUE = re.compile(r"\b\w+\s*[=:]\s*(true|false|yes|no)\b")      # remove=false, approved: yes


def parse_approval(answer: str) -> bool | None:
    """True = clear yes, False = clear no, None = unclear or mixed."""
    text = answer.lower().replace("̇", "").translate(_TO_ASCII)   # "İ".lower() leaves a combining dot
    text = re.sub(r"[’‘`´]", "'", text)                                # curly apostrophes: don’t -> don't
    yes = no = unclear = 0

    for m in _KEY_VALUE.finditer(text):
        yes, no = (yes + 1, no) if m.group(1) in ("true", "yes") else (yes, no + 1)
    text = _KEY_VALUE.sub(" ", text)
    for phrase in YES_PHRASES:
        text, n = re.subn(rf"\b{phrase}\b", " ", text)
        yes += n
    text = re.sub(r"\bnot\s+sure\b", " unsure ", text)

    words = re.findall(r"[\w']+", text)
    for i, w in enumerate(words):
        if w in NEGATORS:
            if any(x in YES_WORDS for x in words[i + 1:i + 3]):    # "don't remove", "do not start"
                no += 1
            else:                                                  # "don't use FP-Growth", "not now"
                unclear += 1
        elif w in YES_WORDS:
            if not any(x in NEGATORS for x in words[max(0, i - 2):i]):   # else already counted as a "no"
                yes += 1
        elif w in NO_WORDS:
            no += 1
        elif w in UNCLEAR_WORDS:
            unclear += 1

    if yes and not no and not unclear:
        return True
    if no and not yes:
        return False
    return None


class UserChannel:
    def ask(self, question: str, approval_key: str = "") -> tuple[str, bool | None]:
        """Return (answer text, approved?): True / False, or None if the answer is not a clear yes or no."""
        raise NotImplementedError


class ConsoleChannel(UserChannel):
    def ask(self, question, approval_key=""):
        print(f"\n[MAIN AGENT asks] {question}")
        answer = input("you> ").strip()
        return answer, parse_approval(answer)


class ScriptedChannel(UserChannel):
    """Answers from a list (used by tests and by `main.py --yes`)."""

    def __init__(self, answers: list[str] | None = None, default: str = "yes"):
        self.answers = list(answers or [])
        self.default = default

    def ask(self, question, approval_key=""):
        answer = self.answers.pop(0) if self.answers else self.default
        print(f"\n[MAIN AGENT asks] {question}\n[auto-answer] {answer}")
        return answer, parse_approval(answer)


class GUIChannel(UserChannel):
    """The agent thread blocks here until the GUI calls `answer()`."""

    def __init__(self):
        self.pending: dict | None = None          # {"question": ..., "approval_key": ...}
        self._answer: tuple[str, bool | None] | None = None
        self._event = threading.Event()

    def ask(self, question, approval_key=""):
        self._answer = None
        self._event.clear()
        self.pending = {"question": question, "approval_key": approval_key}
        self._event.wait()
        self.pending = None
        return self._answer

    def answer(self, text: str, approved: bool | None = None) -> None:
        """approved=True/False: a button was pressed; None: typed text, read by parse_approval."""
        self._answer = (text, parse_approval(text) if approved is None else approved)
        self._event.set()
