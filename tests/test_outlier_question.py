"""The outlier question: the tool writes the numbers, and "yes" always means "remove" (no LLM is called)."""
import json

import pytest

from agents import task_agents
from agents.main_agent import ask_user
from agents.number_check import unsupported_numbers
from agents.outlier_question import DEFAULT_QUESTION, YES_NO, outlier_question, own_words
from agents.prompts import MAIN_AGENT_INSTRUCTIONS
from agents.task_reports import report_block
from agents.user_channel import ScriptedChannel
from core import workspace
from tools import outliers


def ask(session, question, answer="yes"):
    session.ctx.channel = ScriptedChannel([answer])
    reply = json.loads(ask_user(question=question, approval_key="outlier_removal"))
    return reply, [e for e in session.ctx.events.events if e.kind == "question"][-1]


def write_detection(train, test, threshold=98.0, n_train=1582, n_test=395):
    """The 10 % sample of the live test: 41 of 1,582 training and 16 of 395 hold-out baskets."""
    def part(name, n, flagged):
        sizes = [100] * flagged + [2] * (n - flagged)
        return {"invoices": [f"{name}{i}" for i in range(n)], "baskets": [[str(j) for j in range(s)] for s in sizes]}
    data = {"train": part("T", n_train, train), "test": part("X", n_test, test)}
    workspace.write_json("03_baskets.json", data)
    workspace.write_json("04_outliers.json", {"method": "iqr", "k": 3.0, "threshold": threshold,
                                              "train_invoices": data["train"]["invoices"][:train],
                                              "test_invoices": data["test"]["invoices"][:test]})


# ------------------------------------------------------------------ the numbers
def test_every_number_stands_next_to_its_basis(session):
    write_detection(41, 16)
    text = outliers.detection_summary()
    assert "(iqr, k=3): a basket with more than 98 different items" in text
    assert "Training data: 41 of 1,582 baskets (2.59%); these hold 57.1% of all item occurrences." in text
    assert "Hold-out test data: 16 of 395 baskets (4.05%)." in text
    assert "Training and test together: 57 of 1,977 baskets (2.88%)." in text


def test_summary_agrees_with_the_tool_result_and_the_applied_removal(session):
    d = json.loads(task_agents.detect_outliers(method="iqr", k=1.5))
    text = d["summary_text"]
    assert text == outliers.detection_summary()                     # tool result = what the user is asked with
    assert f"{d['outliers_train']:,} of {d['baskets_train']:,} baskets ({d['outlier_share_train']:.2%})" in text
    assert f"{d['share_of_item_occurrences_in_outliers']:.1%} of all item" in text
    assert unsupported_numbers(text, [d]) == []
    ask(session, "Shall I remove them?")
    a = json.loads(task_agents.apply_outlier_decision(remove=True))
    assert f"together: {a['removed_total']:,} of 42 baskets" in text


@pytest.mark.parametrize("train,test,n_test", [(0, 0, 10), (3, 0, 0)])
def test_no_outliers_or_no_test_data(session, train, test, n_test):
    write_detection(train, test, n_train=20, n_test=n_test)
    text = outliers.detection_summary()
    assert f"{train} of 20 baskets" in text and ("Hold-out test data: no baskets" in text) == (n_test == 0)


def test_the_main_agent_gets_the_same_sentence(session):
    d = json.loads(task_agents.detect_outliers(method="iqr", k=1.5))
    assert d["summary_text"] in report_block("detect_outliers", d)
    assert "without numbers" in MAIN_AGENT_INSTRUCTIONS


# ------------------------------------------------------------------ the question: all ten of the live tests
@pytest.mark.parametrize("question,shown", [
    ("The outlier detection found 57 baskets (2.59% of training). Shall I remove them?", "Shall I remove them?"),
    ("I understand you are unsure. Would you like to keep the 57 outlier baskets in the data (no removal) or remove "
     "them? Please answer yes to remove them or no to keep them.", "I understand you are unsure. Shall I remove them?"),
    ("Outlier detection identified 672 baskets (561 train, 111 test) as abnormal. Shall I remove them?",
     "Shall I remove them?"),
    ("Shall I remove the detected outlier baskets (57 total) from the data?", "Shall I remove them?"),
    ("I understand you are unsure. Would you like to keep the outlier baskets in the analysis (answer no to removal) "
     "or remove them (answer yes)? Please reply with yes or no.", "I understand you are unsure. Shall I remove them?"),
    ("Outlier detection found 57 large baskets (threshold 98 items). Shall I remove them?", "Shall I remove them?"),
    ("I understand you are unsure. The detection identified 57 very large baskets (98+ items). Would you like to "
     "remove these outliers before proceeding? Please answer yes or no.",
     "I understand you are unsure. Would you like to remove these outliers before proceeding?"),
    ("The detection found 41 outlier baskets in the training set. Shall I remove them before running the algorithms?",
     "Shall I remove them before running the algorithms?"),
    ("I understand you're uncertain. Removing the 41 large outlier baskets could improve rule quality. Do you want to "
     "remove them now? Yes or No.", "I understand you're uncertain. Do you want to remove them now?"),
    ("Detected 561 outlier baskets in the training set (0.0355 of training baskets) and 111 in the hold‑out set. "
     "Shall I remove these outliers?", "Shall I remove these outliers?"),
])
def test_real_questions_of_the_llm(question, shown):
    assert own_words(question) == shown


@pytest.mark.parametrize("question", [
    "Shall I keep the outlier baskets in the data?", "Shall I leave them in?", "Should I not remove them?",
    "Shouldn't I remove them?", "May I continue without removing them?", "Shall I skip the removal?",
    "Should the removal be avoided?", "Do you want to proceed?", "Is that OK?", "Remove or keep?",
    "Do you want to proceed?** ", "If you say yes the data stays as it is.", "Aykırı sepetleri tutayım mı?",
    "Sepetleri silmeyeyim mi?", "Kaldırmadan devam edeyim mi?", "", "   ", "57?", "12 baskets, remove?",
])
def test_a_question_whose_yes_is_not_the_removal_is_replaced(question):
    assert own_words(question) == DEFAULT_QUESTION


@pytest.mark.parametrize("question", ["Shall I remove them?", "Should these wholesale orders be deleted?",
                                      "Do you approve the removal?", "Aykırı sepetleri kaldırayım mı?",
                                      "Bu sepetleri sileyim mi?"])
def test_a_good_question_stays_in_the_words_of_the_llm(question):
    assert own_words(question) == question


def test_an_explanation_without_numbers_stays():
    text = "IQR is the range between the quartiles.\nShall I remove these baskets?"
    assert own_words(text) == "IQR is the range between the quartiles. Shall I remove these baskets?"


# ------------------------------------------------------------------ ask_user
def test_the_user_sees_the_tool_numbers(session):
    write_detection(41, 16)
    reply, event = ask(session, "The outlier detection found 57 baskets (2.59% of training). Shall I remove them?")
    assert event.text == f"{outliers.detection_summary()}\n\nShall I remove them?\n\n{YES_NO}"
    assert "57 baskets (2.59%" not in event.text and reply["approved"] is True
    assert "57 baskets (2.59%" in event.data["written_by_llm"]      # the log keeps what the LLM wrote


def test_yes_to_an_inverted_question_is_no_hidden_removal(session):
    outliers.detect_outliers(method="iqr", k=1.5)
    _, event = ask(session, "Shall I keep the outlier baskets in the data?")
    assert "Shall I keep" not in event.text and "Shall I remove them?" in event.text and YES_NO in event.text


def test_the_question_shown_on_the_channel_is_the_logged_one(session):
    outliers.detect_outliers(method="iqr", k=1.5)
    seen = []

    class Channel(ScriptedChannel):
        def ask(self, question, approval_key=""):
            seen.append(question)
            return super().ask(question, approval_key)
    session.ctx.channel = Channel(["no"])
    reply = json.loads(ask_user(question="Remove 99 baskets?", approval_key="outlier_removal"))
    assert seen == [outlier_question("Remove 99 baskets?")] and "99" not in seen[0] and reply["approved"] is False


def test_other_questions_are_not_changed(session):
    for key in ("plan", ""):
        ask_user(question="1. data_filtering (test_fraction=0.2). Keep this plan?", approval_key=key)
        event = [e for e in session.ctx.events.events if e.kind == "question"][-1]
        assert event.text == "1. data_filtering (test_fraction=0.2). Keep this plan?" and "written_by_llm" not in event.data


def test_the_question_needs_both_files(session):
    outliers.detect_outliers(method="iqr", k=1.5)
    (workspace.root() / "03_baskets.json").unlink()
    assert "error" in json.loads(ask_user(question="Remove?", approval_key="outlier_removal"))


def test_an_old_detection_file_works_too(session):
    """A workspace written before this change has no summary in it: the text is computed from the files."""
    write_detection(41, 16)
    assert set(workspace.read_json("04_outliers.json")) == {"method", "k", "threshold", "train_invoices", "test_invoices"}
    assert "41 of 1,582" in outlier_question("Remove?")
