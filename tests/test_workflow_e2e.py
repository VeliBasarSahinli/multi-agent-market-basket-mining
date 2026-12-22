"""The whole application from the user's request to the final answer, with a scripted LLM (tests/fake_llm.py) and a small
raw Excel file: agents, tools, approvals, checks, log and the three GUI screens are the real code."""
import json
import time

import pandas as pd
import pytest

from agents import main_agent
from agents.main_agent import Orchestrator
from agents.user_channel import ScriptedChannel
from core import workspace
from core.config import TASK_AGENT_ORDER
from core.events import EventLog
from fake_llm import FakeLLM, ask, call, finish, full_workflow, small_shop, start

REQUEST = "Apply association rule mining with Apriori, Eclat and FP-Growth, minimum support 5%, minimum confidence 0.3."


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """The raw file, the workspace and the logs of the test are in tmp_path: the user's own files stay untouched."""
    raw = tmp_path / "small_shop.xlsx"
    small_shop().to_excel(raw, index=False)
    monkeypatch.setattr("tools.transformation.RAW_DATA", raw)
    monkeypatch.setattr("tools.transformation.CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr("core.events.LOGS", tmp_path / "logs")
    workspace.use(tmp_path / "ws")
    yield tmp_path
    workspace.use(workspace.WORKSPACE)


@pytest.fixture
def run(shop, monkeypatch):
    def _run(main, answers, task=None, requests=(REQUEST,)):
        llm = FakeLLM(main, task)
        monkeypatch.setattr("smolagents.LiteLLMModel.generate", lambda self, messages, **k: llm.generate(self, messages, **k))
        events = EventLog("e2e")
        o = Orchestrator(events, ScriptedChannel(list(answers), default="(no more answers)"))
        return [o.handle(r) for r in requests], events, llm
    return _run


def kinds(events, *wanted):
    return [(e.kind, e.agent) for e in events.events if e.kind in wanted]


def result(name="06_evaluation.json"):
    return json.loads((workspace.root() / name).read_text())


# ------------------------------------------------------------------ the example dialogue (plan, outlier question, follow-up)
def test_full_workflow_and_follow_up(run):
    follow = [start("algorithm_execution", "min_support=0.2"), start("evaluation"), finish()]
    task = {"algorithm_execution": [call("run_algorithms", min_support=0.05, min_confidence=0.3), finish("It ran."),
                                    call("run_algorithms", min_support=0.2, min_confidence=0.3), finish("It ran.")]}
    answers, events, _ = run(full_workflow() + follow, ["Yes, start.", "Yes, remove them."], task,
                             (REQUEST, "Raise the minimum support to 20% and run only the last two agents again."))
    order = [a for k, a in kinds(events, "agent_start")]
    assert order == ["data_transformation", "data_filtering", "feature_extraction", "outlier_detection",
                     "outlier_detection", "algorithm_execution", "evaluation", "algorithm_execution", "evaluation"]
    # one at a time: every start message is followed by the report of the same agent
    pairs = kinds(events, "agent_start", "agent_report")
    assert all(pairs[i] == ("agent_start", pairs[i + 1][1]) and pairs[i + 1][0] == "agent_report"
               for i in range(0, len(pairs), 2))
    assert all(e.data["status"] == "ok" for e in events.events if e.kind == "agent_report")
    assert [e.data["approval_key"] for e in events.events if e.kind == "question"] == ["plan", "outlier_removal"]

    ev = result()                                               # the second answer = the results of the second run
    assert ev["parameters"]["min_support"] == 0.2 and ev["all_algorithms_identical_output"]
    for answer, share in zip(answers, ("5%", "20%")):
        assert f"min support {share}" in answer and "Their speed is compared below." in answer and "Not verified" not in answer
    for v in ev["algorithms"].values():
        assert f"| {v['frequent_itemsets']:,} | {v['rules']:,} | {v['runtime_seconds']} |" in answers[1]
    # the huge baskets are gone, the dirty rows as well, and nothing the LLM invented is shown
    assert result("04_baskets_clean.json") and not any(
        len(b) > 50 for b in result("04_baskets_clean.json")["train"]["baskets"])
    train = pd.read_parquet(workspace.root() / "02_train.parquet")
    assert (train["quantity"] > 0).all() and (train["unit_price"] > 0).all() and "POST" not in set(train["stock_code"])
    assert not any("77,777" in e.text for e in events.events if e.kind in ("agent_report", "chat_main"))


def test_every_llm_call_is_logged_and_the_data_is_not_sent(run):
    _, events, llm = run(full_workflow(), ["Yes", "Yes, remove them."])
    records = [json.loads(line) for line in (events.dir / "llm_calls.jsonl").read_text().splitlines()]
    assert len(records) == len(llm.seen)                        # every call: agent, message sent, answer, duration
    assert all(r["agent"] and r["messages_sent"] and r["answer"] and r["seconds"] >= 0 for r in records)
    assert {r["agent"] for r in records} == {"main_agent", *TASK_AGENT_ORDER}
    sent = str([m for _, m in llm.seen])
    raw = small_shop()
    assert not any(no in sent for no in raw["InvoiceNo"].unique()[:200])         # no invoice of the data
    assert not any(str(int(c)) in sent for c in raw["CustomerID"].dropna().unique()[:200])
    # role and rules, tools/agents, task and the steps so far
    main = next(m for a, m in llm.seen[::-1] if a == "main_agent")
    assert "MAIN AGENT" in str(main[0]) and "data_transformation" in str(main[0]) and REQUEST in str(main)
    assert "Data Filtering (from the tools)" in str(main)


def test_llm_usage_of_the_report_counts_complete_workflows_only(run, shop):
    from experiments.run_experiments import llm_usage
    run(full_workflow() + [ask("plan"), finish("Stopped.")], ["Yes", "Yes, remove them.", "No"],
        requests=(REQUEST, "Run it again."))
    u = llm_usage(shop / "logs").set_index("agent")
    assert set(u["workflows"]) == {1}                                           # the stopped request does not count
    assert u.loc["main_agent", "calls"] == len(full_workflow()) and u.loc["evaluation", "calls"] == 2
    assert u.loc["outlier_detection", "calls"] == 4 and set(u["input_tokens_per_call"]) == {10}
    assert (u["agent_seconds"] >= 0).all() and u.loc["main_agent", "agent_seconds"] > u.loc["evaluation", "agent_seconds"]


def test_wrong_claim_about_the_fastest_algorithm_is_not_shown(run):
    """Live round of 6 December 2026: "FP-Growth the slowest" above a table in which Apriori was the slowest."""
    claim = "All algorithms found the same itemsets. {slow} was the fastest. Apriori, Eclat and FP-Growth ran."
    script = full_workflow()
    script[-1] = finish(claim.format(slow="ALGO"))
    task = {"evaluation": [call("evaluate_results"), finish(claim.format(slow="ALGO"))]}

    def slowest():
        ev = result("05_mining/summary.json")["algorithms"]
        return {"apriori": "Apriori", "eclat": "Eclat", "fpgrowth": "FP-Growth"}[max(ev, key=lambda a: ev[a]["runtime_seconds"])]

    from fake_llm import FakeLLM
    original = FakeLLM.generate

    def generate(self, model, messages, **k):
        msg = original(self, model, messages, **k)
        f = msg.tool_calls[0].function
        if f.name == "final_answer" and "ALGO" in str(f.arguments):
            f.arguments = {"answer": f.arguments["answer"].replace("ALGO", slowest())}
        return msg

    FakeLLM.generate = generate
    try:
        answers, events, _ = run(script, ["Yes", "Yes, remove them."], task)
    finally:
        FakeLLM.generate = original
    report = next(e.text for e in events.events if e.kind == "agent_report" and e.agent == "evaluation")
    for text in (answers[0], report):
        assert "All algorithms found the same itemsets." in text and "Apriori, Eclat and FP-Growth ran." in text
        assert "was the fastest." not in text


# ------------------------------------------------------------------ approvals
def test_no_agent_starts_without_an_approved_plan(run):
    answers, events, _ = run([ask("plan"), start("data_transformation"), finish("Stopped as you wished.")], ["No, stop."])
    assert kinds(events, "agent_start") == [] and answers == ["Stopped as you wished."]


def test_outliers_stay_when_the_user_says_no(run):
    task = {"outlier_detection": [call("detect_outliers", method="iqr", k=3), finish("Done."),
                                  call("apply_outlier_decision", remove=True),          # the LLM disobeys the user ...
                                  call("apply_outlier_decision", remove=False), finish("Kept.")]}
    _, events, _ = run(full_workflow(remove=False), ["Yes", "No, keep them."], task)
    clean, before = result("04_baskets_clean.json"), result("03_baskets.json")
    assert len(clean["train"]["baskets"]) == len(before["train"]["baskets"])            # ... and is refused
    assert [e.text for e in events.events if e.kind == "agent_report" and "kept (no change)" in e.text]


def test_unclear_answer_approves_nothing_and_is_asked_again(run):
    script = full_workflow()
    script.insert(5, ask("outlier_removal"))
    _, events, _ = run(script, ["Yes", "Hmm, I am not sure.", "Yes, remove them."])
    asked = [e.data["approved"] for e in events.events if e.kind == "answer" and e.data["approval_key"] == "outlier_removal"]
    assert asked == [None, True]


# ------------------------------------------------------------------ errors
def test_failed_agent_is_started_again(run):
    script = full_workflow()
    script.insert(8, start("algorithm_execution", "min_support=0.05, min_confidence=0.3"))
    task = {"algorithm_execution": [finish("Now I run the algorithms."), finish("Done."),      # never calls its tool
                                    call("run_algorithms", min_support=0.05, min_confidence=0.3), finish("It ran.")]}
    answers, events, _ = run(script, ["Yes", "Yes"], task)
    status = [e.data["status"] for e in events.events if e.kind == "agent_report" and e.agent == "algorithm_execution"]
    assert status == ["failed", "ok"] and "min support 5%" in answers[0]


def test_wrong_parameter_is_refused_and_corrected(run):
    task = {"algorithm_execution": [call("run_algorithms", min_support=0.5, min_confidence=0.3),     # not in the plan
                                    call("run_algorithms", min_support=0.05, min_confidence=0.3), finish("It ran.")]}
    run(full_workflow(), ["Yes", "Yes"], task)
    assert result("05_mining/summary.json")["parameters"]["min_support"] == 0.05


def test_main_agent_cannot_finish_before_the_evaluation(run):
    script = full_workflow()
    script.insert(8, finish("Everything is finished."))
    answers, events, _ = run(script, ["Yes", "Yes"])
    assert kinds(events, "agent_start")[-1][1] == "evaluation" and "Hold-out test" in answers[0]


def test_crash_of_the_llm_gives_a_plain_answer(run, monkeypatch):
    script = full_workflow()[:2]                                # the script ends: the next call raises an error
    answers, events, _ = run(script, ["Yes"])
    assert answers[0].startswith("I stopped here because") and "Traceback" not in answers[0]
    assert [e for e in events.events if e.kind == "error"]


# ------------------------------------------------------------------ the on-the-spot modification "switch an agent off"
def test_switched_off_agent_is_skipped(run, monkeypatch):
    for module in (main_agent, "agents.workflow_check"):
        target = module if isinstance(module, str) else module.__name__
        monkeypatch.setattr(f"{target}.DISABLED_AGENTS", {"outlier_detection"})
    script = [m for i, m in enumerate(full_workflow()) if i not in (5, 6)]
    answers, events, _ = run(script, ["Yes"])
    assert ("agent_start", "outlier_detection") not in kinds(events, "agent_start")
    assert events.agent_status["outlier_detection"]["status"] == "skipped"
    assert result("05_mining/summary.json")["input_file"] == "03_baskets.json" and "min support 5%" in answers[0]


# ------------------------------------------------------------------ GUI
@pytest.fixture
def gui(shop, monkeypatch):
    """The Streamlit app of gui/app.py with the scripted LLM; the workflow runs in its own thread as in the browser."""
    from streamlit.testing.v1 import AppTest

    import gui.screen_dataset as sd
    import gui.screen_results as sr
    from gui.session import _holder

    ws = shop / "ws"
    ws.mkdir()
    monkeypatch.setattr(sd, "WORKSPACE", ws)
    monkeypatch.setattr(sd, "RAW_DATA", shop / "small_shop.xlsx")
    monkeypatch.setattr(sr, "WORKSPACE", ws)
    monkeypatch.setattr(sr, "EXPORTS", shop / "exports")
    llm = FakeLLM(full_workflow())
    monkeypatch.setattr("smolagents.LiteLLMModel.generate", lambda self, messages, **k: llm.generate(self, messages, **k))
    _holder()["session"] = None
    yield AppTest.from_file(str(main_agent.workspace.WORKSPACE.parent / "gui" / "app.py"), default_timeout=60), _holder
    _holder()["session"] = None


def wait_for(condition, seconds=30):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "the workflow did not get there"
        time.sleep(0.05)


def button(at, label):
    return next(b for b in at.button if b.label.startswith(label))


def test_gui_from_the_example_button_to_the_export(gui, shop):
    at, holder = gui
    at.run()
    assert not at.exception and len(at.chat_message) == 0
    button(at, "Apply association rule mining").click().run()
    session = holder()["session"]
    wait_for(lambda: session.pending_question)                                  # the plan
    at.run()
    assert "waiting for your answer" in at.info[0].value
    button(at, "✅ Approve").click().run()
    wait_for(lambda: (session.pending_question or {}).get("approval_key") == "outlier_removal")
    at.run()
    assert any("Yes = these baskets are removed" in m.value for m in at.markdown)
    at.chat_input[0].set_value("Yes, remove them.").run()                       # typed in natural language
    wait_for(lambda: not session.busy)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.chat_message) == sum(e.kind in ("chat_user", "answer", "question", "chat_main")
                                       for e in session.events.events)
    reports = [m.value for m in at.markdown if "(from the tools)" in m.value]
    assert len(reports) == 7 + 1                                                # 7 reports + the final answer
    assert not any("77,777" in m.value for m in at.markdown)
    assert button(at, "Lower the minimum support")                              # the follow-up request
    assert not button(at, "New session").disabled
    old = session
    button(at, "New session").click().run()
    assert holder()["session"] is not old and not at.exception                 # finished: a new session starts

    at.sidebar.radio[0].set_value("1 · Dataset Manager").run()
    assert not at.exception, [e.value for e in at.exception]
    assert {m.label: m.value for m in at.metric}["Records"] == f"{len(small_shop()):,}"
    at.selectbox[0].set_value(at.selectbox[0].options[-1]).run()                # the output of Agent 2
    at.text_input[0].set_value("PRODUCT 1").run()
    assert not at.exception and any("matching records" in m.value for m in at.markdown)
    at.text_input[0].set_value("(").run()                                       # not a regular expression
    assert not at.exception

    at.sidebar.radio[0].set_value("3 · Results & Analysis").run()
    assert not at.exception, [e.value for e in at.exception]
    ev = result()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Frequent itemsets"] == f"{ev['algorithms']['eclat']['frequent_itemsets']:,}"
    button(at, "Save figures").click().run()
    saved = {p.name for p in (shop / "exports" / "results").glob("*")}
    assert not at.exception and {"comparison.csv", "runtime.png", "memory.png", "eclat_rules.csv"} <= saved


def test_gui_without_any_results(gui):
    at, _ = gui
    at.run()
    at.sidebar.radio[0].set_value("3 · Results & Analysis").run()
    assert not at.exception and any("No results yet" in i.value for i in at.info)
    at.sidebar.radio[0].set_value("1 · Dataset Manager").run()
    assert not at.exception


def test_new_session_waits_for_a_running_workflow(gui):
    at, holder = gui
    at.run()
    button(at, "Apply association rule mining").click().run()
    session = holder()["session"]
    wait_for(lambda: session.pending_question)
    at.run()
    button(at, "New session").click().run()
    assert holder()["session"] is session and not at.exception                  # nothing is lost during a run
    assert any("A workflow is running" in t.value for t in at.toast)


def test_gui_reject_button_starts_nothing(gui):
    at, holder = gui
    at.run()
    button(at, "Apply association rule mining").click().run()
    session = holder()["session"]
    wait_for(lambda: session.pending_question)
    at.run()
    button(at, "❌ Reject").click().run()
    wait_for(lambda: not session.busy or session.pending_question)     # the script starts the agents anyway: refused
    assert kinds(session.events, "agent_start") == []
