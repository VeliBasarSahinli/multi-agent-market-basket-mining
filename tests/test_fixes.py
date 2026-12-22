"""One test (or more) per problem fixed after the code review of 1 December 2026.
No LLM is called in these tests."""
import inspect
import json

import pandas as pd
import pytest

from agents import task_agents
from agents.number_check import numbers_come_from_tools
from agents.task_reports import report_block
from core import workspace
from core.config import DEFAULTS
from core.events import EventLog
from tools import evaluation, features, filtering, mining, outliers


# ---------------------------------------------------------------- helpers
def write_baskets(train: list[list[str]], test: list[list[str]]) -> None:
    workspace.write_json("03_baskets.json", {
        "train": {"invoices": [f"T{i}" for i in range(len(train))], "baskets": train},
        "test": {"invoices": [f"X{i}" for i in range(len(test))], "baskets": test}})
    items = sorted({i for b in train + test for i in b})
    pd.DataFrame({"stock_code": items, "description": [f"ITEM {i}" for i in items]}).to_csv(
        workspace.path("03_items.csv"), index=False)


# 100 training baskets: A and B appear together in exactly 7 of them, C in the other 93
TRAIN_100 = [["A", "B"]] * 7 + [["C"]] * 93
TEST_3 = [["A", "B"], ["C"], ["A", "B", "C"]]


# ---------------------------------------------------------------- 1. typed approvals: yes / no / unclear
@pytest.mark.parametrize("answer,expected", [
    # clear yes (the typical examples first)
    ("Yes, start.", True), ("Yes, remove them.", True), ("Remove them", True), ("ok", True),
    ("evet", True), ("tamam, kaldır", True), ("tabii, başla", True), ("no problem, go ahead", True),
    ("remove=true", True), ("Yes, approved.", True),
    # clear no
    ("no", False), ("No, not now", False), ("keep them", False), ("remove=false", False),
    ("remove = false", False), ("never remove them", False), ("don’t remove", False),   # curly apostrophe
    ("do not remove", False), ("hayır, kaldırma", False), ("HAYIR", False), ("İptal", False), ("olmaz", False),
    # unclear or mixed: nothing is approved, the main agent asks again
    ("Yes, but don't use FP-Growth", None), ("evet ama FP-Growth kullanma", None), ("Yes, keep them", None),
    ("I'm not sure", None), ("emin değilim", None), ("hmm", None), ("proceed without removing", None),
    ("maybe later", None),
])
def test_typed_approval_is_yes_no_or_unclear(answer, expected):
    from agents.user_channel import parse_approval
    assert parse_approval(answer) is expected


def test_unclear_answer_approves_nothing_and_asks_again(session):
    from agents.main_agent import ask_user, start_task_agent
    from agents.user_channel import ScriptedChannel
    session.ctx.channel = ScriptedChannel(["Yes, but don't use FP-Growth"])
    reply = json.loads(ask_user(question="Shall I start?", approval_key="plan"))
    assert reply["approved"] is False and reply["unclear"] is True and "ask the user again" in reply["note"].lower()
    assert session.ctx.approvals["plan"] is False
    assert json.loads(start_task_agent(agent_name="data_transformation", instruction="x"))["status"] == "failed"
    answer_event = [e for e in session.ctx.events.events if e.kind == "answer"][-1]
    assert answer_event.data["approved"] is None                  # the GUI shows the "not clear" note


def test_typed_no_to_the_outlier_question_blocks_removal(session):
    from agents.main_agent import ask_user
    from agents.user_channel import ScriptedChannel
    outliers.detect_outliers()
    session.ctx.channel = ScriptedChannel(["remove=false"])
    assert json.loads(ask_user(question="Shall I remove them?", approval_key="outlier_removal"))["approved"] is False
    with pytest.raises(Exception, match="approved"):
        task_agents.apply_outlier_decision(remove=True)


def test_buttons_still_decide_directly():
    from agents.user_channel import GUIChannel
    ch = GUIChannel()
    ch.answer("whatever text", approved=True)
    assert ch._answer == ("whatever text", True)
    ch.answer("Yes, but don't use FP-Growth")                     # typed: read by the parser
    assert ch._answer[1] is None


# ---------------------------------------------------------------- 2. phase of the outlier agent
@pytest.mark.parametrize("instruction,expected", [
    ("Phase detect: find abnormal baskets (iqr, k=3). Do not apply any removal yet.", "detect"),
    ("Phase detect with k=2; phase apply follows after the user's approval", "detect"),
    ("Detect outliers with method iqr and k=3", "detect"),          # no explicit phase
    ("Please apply the decision later", "detect"),                   # a stray "apply" is not a phase
    ("Phase apply: remove=true", "apply"),
    ("Apply the user's decision (phase: apply, remove=false)", "apply"),
    ("phase=apply remove=true", "apply"),
])
def test_outlier_phase_is_read_from_the_explicit_phase(session, instruction, expected):
    outliers.detect_outliers()                       # an earlier detection exists
    assert task_agents.outlier_phase(instruction) == expected


def test_apply_phase_needs_a_detection_result(session):
    assert task_agents.outlier_phase("Phase apply: remove=true") == "detect"   # nothing detected yet


def test_new_detection_with_another_k_is_not_mistaken_for_apply(session):
    # demo scenario: k=3 was detected before, the user now asks for k=2
    outliers.detect_outliers(k=3.0)
    agent = task_agents.create_task_agent(
        "outlier_detection", "Phase detect: find outliers again with k=2, do not apply any removal yet")
    assert set(agent.tools) == {"detect_outliers", "final_answer"}


def test_apply_phase_gets_only_the_apply_tool(session):
    outliers.detect_outliers()
    agent = task_agents.create_task_agent("outlier_detection", "Phase apply: remove=true")
    assert set(agent.tools) == {"apply_outlier_decision", "final_answer"}


# ---------------------------------------------------------------- 3. one place for the defaults
@pytest.mark.parametrize("func,param,key", [
    (filtering.filter_data, "sample_fraction", "sample_fraction"),
    (filtering.filter_data, "test_fraction", "test_fraction"),
    (filtering.filter_data, "seed", "seed"),
    (features.build_baskets, "min_basket_size", "min_basket_size"),
    (outliers.detect_outliers, "method", "outlier_method"),
    (outliers.detect_outliers, "k", "outlier_k"),
    (mining.run_algorithms, "min_support", "min_support"),
    (mining.run_algorithms, "min_confidence", "min_confidence"),
    (mining.run_algorithms, "max_len", "max_len"),
    (mining.run_algorithms, "repeats", "repeats"),
    (evaluation.evaluate_results, "top_k", "top_k"),
])
def test_tool_defaults_come_from_config(func, param, key):
    assert inspect.signature(func).parameters[param].default == DEFAULTS[key]


def test_agent_tools_use_config_defaults_when_the_llm_sends_null(session, monkeypatch):
    seen = {}
    monkeypatch.setattr(filtering, "filter_data", lambda **kw: seen.setdefault("filter", kw) and {})
    monkeypatch.setattr(mining, "run_algorithms", lambda **kw: seen.setdefault("mine", kw) and {})
    task_agents.filter_records(country="", sample_fraction=None, test_fraction=None, seed=None)
    task_agents.run_algorithms(min_support=None, min_confidence=None, max_len=None, algorithms="", repeats=None)
    f, m = seen["filter"], seen["mine"]
    assert (f["sample_fraction"], f["test_fraction"], f["seed"]) == \
        (DEFAULTS["sample_fraction"], DEFAULTS["test_fraction"], DEFAULTS["seed"])
    assert (m["min_support"], m["min_confidence"], m["max_len"], m["repeats"]) == \
        (DEFAULTS["min_support"], DEFAULTS["min_confidence"], DEFAULTS["max_len"], DEFAULTS["repeats"])
    assert m["algorithms"] == DEFAULTS["algorithms"]


def test_main_agent_prompt_shows_the_config_defaults(session):
    prompt = session.agent.prompt_templates["system_prompt"]
    for text in (f"min_support={DEFAULTS['min_support']:g}", f"min_confidence={DEFAULTS['min_confidence']:g}",
                 f"test_fraction={DEFAULTS['test_fraction']:g}", f"k={DEFAULTS['outlier_k']:g}"):
        assert text in prompt


# ---------------------------------------------------------------- 4. numbers in the reports come from the tools
def test_tools_report_the_totals_themselves(session):
    rows = [  # invoice, code, description, quantity, price, country, cancelled, adjustment
        ("1001", "85123A", "HEART", 2, 2.5, "UK", False, False),
        ("1001", "85123A", "HEART", 2, 2.5, "UK", False, False),       # duplicate
        ("C1002", "22423", "CAKE", -1, 5.0, "UK", True, False),         # cancelled
        ("1003", "POST", "POSTAGE", 1, 18.0, "France", False, False),   # not a product
        ("1004", "22423", "CAKE", 0, 5.0, "UK", False, False),          # quantity <= 0
        ("1005", "22423", "CAKE", 1, 5.0, "UK", False, False),
        ("1006", "84029E", "WARMER", 3, 4.0, "France", False, False),
    ]
    df = pd.DataFrame(rows, columns=["invoice_no", "stock_code", "description", "quantity", "unit_price",
                                     "country", "is_cancelled", "is_adjustment"])
    df.to_parquet(workspace.path("01_transformed.parquet"), index=False)

    f = filtering.filter_data(test_fraction=0.34)
    assert f["rows_removed_total"] == f["rows_before"] - f["rows_after"] == 4
    b = features.build_baskets()
    assert b["baskets_total"] == b["baskets_train"] + b["baskets_test_holdout"] == 3


def test_outlier_tools_report_the_totals_themselves(session):
    d = outliers.detect_outliers(method="iqr", k=1.5)
    assert d["outliers_total"] == d["outliers_train"] + d["outliers_test"] == 10
    a = outliers.apply_outlier_decision(remove=True)
    assert a["removed_total"] == a["removed_train"] + a["removed_test"] == 10


def test_second_failure_of_the_number_check_marks_the_numbers(session):
    session.ctx.tool_history.append({"tool": "filter_records", "result": {"rows_before": 541909, "rows_after": 522504}})
    agent = session.agent
    with pytest.raises(ValueError, match="19405"):
        numbers_come_from_tools("removed 19,405 rows", None, agent=agent)
    assert numbers_come_from_tools("removed 19,405 rows", None, agent=agent) is True   # let through ...
    assert agent._unverified_numbers == ["19405"]                                      # ... but marked


def test_main_agent_number_check_starts_fresh_for_every_message(session, monkeypatch):
    session.agent._number_check_failed = True       # left over from an earlier message of the session
    seen = {}

    def fake_run(task, reset=True):
        seen["flag_at_start"] = session.agent._number_check_failed
        session.agent._unverified_numbers = ["123"]
        return "There are 123 rules."

    monkeypatch.setattr(session.agent, "run", fake_run)
    answer = session.handle("hello")
    assert seen["flag_at_start"] is False
    assert "Not verified: 123" in answer


# ---------------------------------------------------------------- 5. clear names for the two hold-out counts
def test_holdout_counts_have_distinct_names(session):
    write_baskets(TRAIN_100, TEST_3)
    mining.run_algorithms(min_support=0.05)
    ev = evaluation.evaluate_results()
    assert ev["holdout_baskets"] == 3                                        # every hold-out basket
    assert " of 2 tested hold-out baskets" in ev["algorithms"]["apriori"]["holdout"]["hit_rate_result"]   # >= 2 items
    assert "test_baskets" not in json.dumps(ev)
    report = report_block("evaluate_results", ev)
    assert "3 hold-out baskets in total" in report and "of 2 tested hold-out baskets" in report
    assert "hit_rate_sample_baskets" not in json.dumps(ev)          # (a bare number was misread in the live test)


# ---------------------------------------------------------------- 6. run counter of the main agent
def test_questions_to_the_user_do_not_count_as_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("core.events.LOGS", tmp_path)
    log = EventLog("t")
    log.set_status("main_agent", "running")                  # one user message ...
    for _ in range(2):                                        # ... with two questions (plan, outliers)
        log.set_status("main_agent", "waiting for user")
        log.set_status("main_agent", "running")
    log.set_status("main_agent", "done")
    log.set_status("main_agent", "running")                  # a second user message
    assert log.agent_status["main_agent"]["runs"] == 2


# ---------------------------------------------------------------- 7. floating-point threshold
def test_min_count_is_not_raised_by_floating_point_noise(session):
    assert 0.07 * 100 > 7                                     # the float noise this test is about
    write_baskets(TRAIN_100, TEST_3)
    s = mining.run_algorithms(min_support=0.07)
    assert s["min_count"] == 7
    assert s["algorithms"]["apriori"]["frequent_itemsets"] == 4   # A, B, C and {A, B} (7 baskets = 7 %)


# ---------------------------------------------------------------- 8. "identical output" check
def test_identical_output_with_three_algorithms(session):
    write_baskets(TRAIN_100, TEST_3)
    mining.run_algorithms(min_support=0.05)
    ev = evaluation.evaluate_results()
    assert ev["all_algorithms_identical_output"] is True
    assert set(ev["itemset_agreement_jaccard"]) == {"apriori vs eclat", "apriori vs fpgrowth", "eclat vs fpgrowth"}


def test_identical_output_is_not_applicable_for_one_algorithm(session):
    write_baskets(TRAIN_100, TEST_3)
    mining.run_algorithms(min_support=0.05, algorithms=["eclat"])
    ev = evaluation.evaluate_results()
    assert ev["all_algorithms_identical_output"] is None and ev["itemset_agreement_jaccard"] == {}


def test_no_itemsets_at_all_counts_as_identical(session):
    write_baskets(TRAIN_100, TEST_3)
    mining.run_algorithms(min_support=0.95)                  # nothing is that frequent (C: 93 %)
    ev = evaluation.evaluate_results()
    assert ev["algorithms"]["apriori"]["frequent_itemsets"] == 0
    assert ev["all_algorithms_identical_output"] is True
    assert set(ev["itemset_agreement_jaccard"].values()) == {1.0}


def test_identical_output_detects_a_difference(session, monkeypatch):
    write_baskets(TRAIN_100, TEST_3)
    mining.run_algorithms(min_support=0.05)
    p = workspace.path("05_mining") / "eclat_itemsets.parquet"
    pd.read_parquet(p).iloc[1:].to_parquet(p, index=False)   # one itemset fewer for Eclat
    ev = evaluation.evaluate_results()
    assert ev["all_algorithms_identical_output"] is False
    assert ev["itemset_agreement_jaccard"]["apriori vs fpgrowth"] == 1.0
    assert ev["itemset_agreement_jaccard"]["apriori vs eclat"] < 1.0


# ---------------------------------------------------------------- 9. no LiteLLM noise in the terminal
def test_litellm_feedback_messages_are_switched_off():
    import litellm

    import core.llm  # noqa: F401  (sets the flag on import)
    assert litellm.suppress_debug_info is True
