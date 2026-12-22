"""Regression tests for the six problems found in the live test of 1 December 2026 (real LLM, whole application).
No LLM is called: the real smolagents main agent is driven by a scripted model."""
import json

import pytest
from smolagents import FinalAnswerTool, LiteLLMModel
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole

from agents import main_agent, plan_check, task_agents, workflow_check
from agents.main_agent import ask_user, start_task_agent
from agents.number_check import numbers_come_from_tools
from agents.plan_check import check_parameters, mentions, plan_values
from agents.user_channel import ScriptedChannel
from core import llm, workspace
from core.config import DEFAULTS, TASK_AGENT_ORDER
from core.events import EventLog
from tools import filtering, outliers

PLAN = ("Plan:\n1. data_transformation\n2. data_filtering (no country filter, sample_fraction=1, test_fraction=0.2)\n"
        "3. feature_extraction\n4. outlier_detection (method=iqr, k=3)\n5. algorithm_execution (min_support=0.01, "
        "min_confidence=0.3, max_len=default, repeats=default)\n6. evaluation. Shall I start?")
MAIN_TOOLS = [start_task_agent, ask_user, FinalAnswerTool()]


def groq_error(failed_generation: str) -> Exception:
    body = {"error": {"message": "x", "type": "invalid_request_error", "code": "tool_use_failed",
                      "failed_generation": failed_generation}}
    return Exception("litellm.BadRequestError: GroqException - " + json.dumps(body, separators=(",", ":")))


def recovered(failed_generation: str, tools=MAIN_TOOLS):
    msg = llm._recover_failed_generation(groq_error(failed_generation), tools)
    return None if msg is None else (msg.tool_calls[0].function.name, msg.tool_calls[0].function.arguments)


# ------------------------------------------------------------------ 1. broken calls never become a final answer
QUESTION = {"approval_key": "outlier_removal", "question": "Detected 41 outlier baskets. Shall I remove them?"}


@pytest.mark.parametrize("generation", [
    json.dumps(QUESTION, indent=2),                              # run A3: only the arguments, no tool name
    json.dumps(QUESTION) + "}",                                  # ... with one brace too many
    json.dumps({"name": "ask_user", "arguments": QUESTION}),
    "<|channel|>commentary to=functions.ask_user <|constrain|>json<|message|>" + json.dumps(QUESTION),
])
def test_ask_user_call_is_rebuilt(generation):
    assert recovered(generation) == ("ask_user", QUESTION)


@pytest.mark.parametrize("generation", [
    '{"approval_key": "outlier_removal", "question": "Detected 41 outlier bask',      # cut off
    '{"something": "that fits no tool of this agent at all", "other": 1}',
    '{"name": "start_task_agent", "arguments": {"agent_name": "evaluation", ',
    '["a list of things that is no tool call either, long enough"]',
    "", "We",
    # second live test: a thought of the model had become the final answer
    "We have evaluation done. Need final answer summary.", "We have all steps, now give final answer.",
    "We must now give final answer summary.", "Now we need to produce the summary of the whole workflow.",
])
def test_unusable_output_is_retried_and_never_an_answer(generation):
    assert recovered(generation) is None


def test_text_reports_are_still_recovered():
    report = "**Summary**: the dataset was transformed, 541,909 records and 12 features."
    assert recovered(report) == ("final_answer", {"answer": report})
    short = "The filtered dataset contains **522,504 rows** after the data-filtering step."      # run E
    assert recovered(short) == ("final_answer", {"answer": short})
    assert recovered(json.dumps({"name": "final_answer", "arguments": {"answer": report}})) == \
        ("final_answer", {"answer": report})
    assert recovered(json.dumps({"name": "answer", "arguments": report})) == ("final_answer", {"answer": report})


def test_rate_limit_waits_do_not_use_up_the_retries_of_broken_calls(tmp_path, monkeypatch):
    monkeypatch.setattr("core.events.LOGS", tmp_path)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    errors = [Exception("429 rate limit, try again in 5s")] * llm.LLM_MAX_RETRIES + [groq_error("")] * 3
    ok = ChatMessage(role=MessageRole.ASSISTANT, content="fine", tool_calls=None)
    monkeypatch.setattr(LiteLLMModel, "generate", lambda self, *a, **k: ok if not errors else _raise(errors.pop(0)))
    model = llm.LoggedModel("groq/test", "main_agent", EventLog("t"))
    assert model.generate([], tools_to_call_from=MAIN_TOOLS).content == "fine"


def _raise(e):
    raise e


# ------------------------------------------------------------------ scripted model + fake task agents
def call(name, **arguments):
    return ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[ChatMessageToolCall(
        id=f"c{id(arguments)}", type="function", function=ChatMessageToolCallFunction(name=name, arguments=arguments))])


def start(agent, instruction="x"):
    return call("start_task_agent", agent_name=agent, instruction=instruction)


def final(text):
    return call("final_answer", answer=text)


# the files the outlier question is built from
FILES = {"03_baskets.json": {"train": {"invoices": ["T1", "T2"], "baskets": [["A"], ["A", "B", "C"]]},
                             "test": {"invoices": ["X1"], "baskets": [["A"]]}},
         "04_outliers.json": {"method": "iqr", "k": 3, "threshold": 2.0, "train_invoices": ["T2"], "test_invoices": []}}


@pytest.fixture
def scripted(session, monkeypatch):
    """Returns run(message, steps, answers) -> (answer, messages sent to the model at every step)."""
    monkeypatch.setattr(workspace, "_dir", workspace.root().parent / "fresh")
    session.ctx.approved_plan = None

    class FakeTaskAgent:
        def __init__(self, name, instruction):
            self.name, self.instruction = name, instruction

        def run(self, task):
            stage = TASK_AGENT_ORDER.index(self.name) + 1
            out = workflow_check.STAGE_OUTPUT[self.name]
            if self.name == "outlier_detection" and "Phase apply" not in self.instruction:
                workspace.invalidate_after(3)
                out = "04_outliers.json"
            else:
                workspace.invalidate_after(stage)
            workspace.write_json(out, FILES.get(out, {}))
            tool = next(iter(task_agents.TASK_AGENTS[self.name][2]))
            record = {"tool": tool, "ok": True, "result": {}}
            session.ctx.tool_results[self.name].append(record)
            return "done"

    monkeypatch.setattr(main_agent, "create_task_agent", FakeTaskAgent)
    monkeypatch.setattr(main_agent, "report_block", lambda *a: "")

    def run(message, steps, answers=("yes",) * 5):
        session.ctx.channel = ScriptedChannel(list(answers))
        steps, sent = list(steps), []

        def generate(messages, **kwargs):
            sent.append(messages)
            step = steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step
        session.agent.model.generate = generate
        answer = session.handle(message)
        assert not steps, f"{len(steps)} scripted steps were not used"
        return answer, sent
    return run


PREPARE = [call("ask_user", question=PLAN, approval_key="plan"), start("data_transformation"), start("data_filtering"),
           start("feature_extraction"), start("outlier_detection", "Phase detect: iqr, k=3")]
DECIDE = [call("ask_user", question="Shall I remove them?", approval_key="outlier_removal"),
          start("outlier_detection", "Phase apply: remove=true"), start("algorithm_execution")]


def text_of(messages) -> str:
    return json.dumps([str(m.content) for m in messages])


# ------------------------------------------------------------------ 2. approved plan <-> parameters
def approve(session, plan=PLAN, *later):
    session.ctx.events.emit("chat_user", "user", "Apply association rule mining with minimum support 1%.")
    session.ctx.channel = ScriptedChannel(["Yes, start."])
    ask_user(question=plan, approval_key="plan")
    for text in later:
        session.ctx.events.emit("chat_user", "user", text)


def test_plan_values_are_read():
    v = plan_values(PLAN)
    assert v == {"sample_fraction": 1.0, "test_fraction": 0.2, "outlier_method": "iqr", "outlier_k": 3.0,
                 "min_support": 0.01, "min_confidence": 0.3, "max_len": None, "repeats": DEFAULTS["repeats"]}


def test_run_c_wrong_test_fraction_is_refused_by_the_tool(session, monkeypatch):
    ran = []
    monkeypatch.setattr(filtering, "filter_data", lambda **kw: ran.append(kw) or {})
    approve(session)
    with pytest.raises(Exception, match="test_fraction=0.5 .approved: 0.2"):
        task_agents.filter_records(country="", sample_fraction=1, test_fraction=0.5, seed=42)
    assert ran == [] and session.ctx.tool_results["data_filtering"][-1]["ok"] is False
    task_agents.filter_records(country="", sample_fraction=1, test_fraction=0.2, seed=42)
    assert ran[0]["test_fraction"] == 0.2


@pytest.mark.parametrize("later,values,ok", [
    # no follow-up: only the plan (or the default of a parameter the plan does not name)
    ((), {"min_support": 0.01, "min_confidence": 0.3, "max_len": None, "repeats": DEFAULTS["repeats"]}, True),
    ((), {"min_support": 0.02}, False), ((), {"max_len": 10}, False), ((), {"k": 2}, False), ((), {"seed": 7}, False),
    ((), {"k": 3, "method": "iqr"}, True), ((), {"method": "zscore_log"}, False), ((), {"min_basket_size": 1}, True),
    # follow-up requests
    (("Lower the minimum support to 0.5% and run only the last two agents again.",), {"min_support": 0.005}, True),
    (("Lower the minimum support to 0.5% and run only the last two agents again.",), {"min_support": 0.01}, False),
    (("Lower the minimum support to 0.5% and run only the last two agents again.",), {"min_confidence": 0.3}, True),
    (("Minimum desteği %0,5 yap ve son iki ajanı tekrar çalıştır.",), {"min_support": 0.005}, True),
    (("Use a support threshold of 2 percent",), {"min_support": 0.02}, True),
    (("try 0.5% instead",), {"min_support": 0.005}, True),
    (("Run it on a 10% sample of the invoices with support 1%",), {"sample_fraction": 0.1, "min_support": 0.01}, True),
    (("Run it on a 10% sample of the invoices with support 1%",), {"sample_fraction": 0.01}, False),
    (("Run the last two agents again with min support 2%",), {"min_support": 0.02}, True),
    (("use method zscore_log with k=2",), {"method": "zscore_log", "k": 2}, True),
    (("use method zscore_log with k=2",), {"method": "iqr", "k": 3}, False),
    (("use 30% of the invoices as hold-out test data",), {"test_fraction": 0.3, "sample_fraction": 1}, True),
    (("Run it on 10% of the invoices with minimum support 1%",), {"sample_fraction": 0.1, "min_support": 0.01}, True),
    (("Lower the support from 1% to 0.5%",), {"min_support": 0.005}, True),
    (("min support 2%, min confidence 0.5 and a hold-out of 30%",),
     {"min_support": 0.02, "min_confidence": 0.5, "test_fraction": 0.3}, True),
    (("min support 2%, min confidence 0.5 and a hold-out of 30%",), {"min_confidence": 0.3}, False),
    (("time every algorithm 5 times",), {"repeats": 5}, True),
    # a value from an earlier follow-up stays allowed
    (("Use min support 0.5%", "Now run it again"), {"min_support": 0.005}, True),
    # numbers that are no parameter values must not block anything
    (("Run agents 4-6 again and keep the outliers",), {"k": 3, "min_support": 0.01}, True),
    (("Run the last 2 agents again and list the top 10 rules by confidence",), {"min_confidence": 0.3, "repeats": DEFAULTS["repeats"]}, True),
    (("5. ve 6. ajanı tekrar çalıştır",), {"repeats": DEFAULTS["repeats"], "min_support": 0.01}, True),
    # country
    ((), {"country": "Germany"}, False), (("keep only the UK",), {"country": "United Kingdom"}, True),
    (("keep only Germany",), {"country": "Germany"}, True), ((), {"country": None}, True),
])
def test_parameters_must_be_the_approved_ones(session, later, values, ok):
    approve(session, PLAN, *later)
    if ok:
        check_parameters(values)
    else:
        with pytest.raises(ValueError, match="not what the user approved"):
            check_parameters(values)


def test_a_newly_approved_plan_replaces_the_old_one(session):
    approve(session)
    session.ctx.channel = ScriptedChannel(["yes"])
    ask_user(question=PLAN.replace("test_fraction=0.2", "test_fraction=0.3"), approval_key="plan")
    check_parameters({"test_fraction": 0.3})
    with pytest.raises(ValueError):
        check_parameters({"test_fraction": 0.2})


def test_a_rejected_plan_changes_nothing(session):
    approve(session)
    session.ctx.channel = ScriptedChannel(["no"])
    ask_user(question=PLAN.replace("test_fraction=0.2", "test_fraction=0.3"), approval_key="plan")
    assert "test_fraction=0.2" in session.ctx.approved_plan["text"]


def test_approved_removal_cannot_silently_become_keep(session):
    outliers.detect_outliers()
    ask_user(question="Remove?", approval_key="outlier_removal")                 # the fixture answers "yes"
    with pytest.raises(Exception, match="approved the removal"):
        task_agents.apply_outlier_decision(remove=False)
    session.ctx.events.emit("chat_user", "user", "Run it again but keep the outliers.")
    task_agents.apply_outlier_decision(remove=False)


# ------------------------------------------------------------------ 3. the workflow is finished before the answer
def test_run_d_skipped_evaluation_is_sent_back(scripted, session):
    answer, sent = scripted("go", PREPARE + DECIDE + [final("All done."), start("evaluation"), final("All done.")])
    assert session.ctx.started[-1] == "evaluation" and answer == "All done."
    assert "Next step: start evaluation" in text_of(sent[-2])


def test_stopping_after_the_detection_is_sent_back(scripted, session):
    answer, sent = scripted("go", PREPARE + [final("{...}")] + DECIDE + [start("evaluation"), final("Finished.")])
    assert "Phase apply:" in text_of(sent[len(PREPARE) + 1]) and answer == "Finished."


def test_partial_run_is_possible_but_visible(scripted):
    answer, _ = scripted("only transform", PREPARE[:2] + [final("Transformed."), final("Only transformed.")])
    assert answer.startswith("Only transformed.") and "Not run yet: data_filtering" in answer


def test_every_premature_answer_is_sent_back_as_long_as_there_is_progress(scripted):
    answer, _ = scripted("go", PREPARE + DECIDE[:2] + [final("a"), DECIDE[2], final("b"), start("evaluation"), final("c")])
    assert answer == "c"


def test_stop_of_the_user_is_respected(scripted):
    answer, _ = scripted("go", PREPARE + [DECIDE[0], final("Stopped.")], answers=["yes", "Stop everything, please."])
    assert answer.startswith("Stopped.") and "Not run yet" in answer


def test_follow_up_of_the_last_two_agents_needs_no_more(scripted, session):
    scripted("go", PREPARE + DECIDE + [start("evaluation"), final("First.")])
    answer, _ = scripted("again", [start("algorithm_execution"), final("x"), start("evaluation"), final("Second.")])
    assert answer == "Second." and session.ctx.started == ["algorithm_execution", "evaluation"]


def test_switched_off_agents_are_not_missing(session, monkeypatch):
    monkeypatch.setattr(workflow_check, "DISABLED_AGENTS", {"outlier_detection"})
    assert "outlier_detection" not in workflow_check.missing_agents()


# ------------------------------------------------------------------ 4. no false "Not verified"
def test_numbers_of_the_detect_phase_stay_known_after_the_apply_phase(session):
    d = json.loads(task_agents.detect_outliers(method="iqr", k=1.5))
    session.ctx.tool_results["outlier_detection"] = []              # what starting the agent again does
    task_agents.apply_outlier_decision(remove=False)
    text = f"{d['outliers_total']} outliers, threshold {d['threshold_items_per_basket']}, {d['largest_basket_sizes'][0]}"
    assert numbers_come_from_tools(text, None, agent=session.agent) is True
    with pytest.raises(ValueError, match="77777"):                  # invented numbers are still found
        numbers_come_from_tools("77,777 outliers", None, agent=session.agent)


def test_earlier_answers_of_the_llm_are_no_number_source(session):
    session.agent.task = "Your answer began: 88888 itemsets"
    with pytest.raises(ValueError, match="88888"):
        numbers_come_from_tools("88888 itemsets", None, agent=session.agent)


# ------------------------------------------------------------------ 5. plain words instead of a technical error
@pytest.mark.parametrize("error,reason", [(groq_error(""), "did not give a usable answer"),
                                          (Exception("GroqException 429 rate limit reached"), "rate limit")])
def test_run_b_llm_error_is_explained_in_plain_words(scripted, session, error, reason):
    answer, _ = scripted("go", [PREPARE[0], error], answers=["No. Please stop, do not run anything."])
    assert reason in answer and "No task agent was started." in answer
    assert not any(word in answer for word in ("Groq", "litellm", "Exception", "Error"))
    assert any("main agent stopped" in e.text for e in session.ctx.events.events if e.kind == "error")   # log keeps it


# ------------------------------------------------------------------ 6. long sessions stay small
def test_later_requests_get_a_summary_instead_of_all_earlier_steps(scripted):
    scripted("First request", PREPARE + DECIDE + [start("evaluation"), final("First answer.")])
    _, sent2 = scripted("Second request", [start("algorithm_execution"), start("evaluation"), final("Second answer.")])
    first_call = text_of(sent2[0])
    assert "Second request" in first_call and "The user asked: First request" in first_call
    assert "First answer." in first_call and "test_fraction=0.2" in first_call and "Missing: none" in first_call
    assert len(sent2[0]) == 2                                        # system prompt + task, no earlier steps

    for i in range(6):                                               # ... and it does not grow with the session
        _, sent = scripted(f"Request {i} " + "long text " * 60,
                           [start("algorithm_execution"), start("evaluation"), final("Answer " * 200)])
    assert len(sent[0]) == 2 and len(str(sent[0][1].content)) < 5000


# ------------------------------------------------------------------ second live test (2 December 2026)
# (the final answer: tests/test_final_results.py)
def test_crashed_task_agent_is_reported_in_plain_words(session, monkeypatch):
    class Crashing:
        def __init__(self, *a):
            pass

        def run(self, task):
            session.ctx.tool_results["outlier_detection"].append(
                {"tool": "detect_outliers", "ok": True, "result": json.loads(task_agents.detect_outliers())})
            raise groq_error("")

    monkeypatch.setattr(main_agent, "create_task_agent", Crashing)
    report = main_agent._run_task_agent(session.ctx, "outlier_detection", "Phase detect")
    shown = [e for e in session.ctx.events.events if e.kind == "agent_report"][-1].text
    for text in (report, shown):
        assert "no usable answer" in text and "Groq" not in text and "litellm" not in text
    assert json.loads(report)["status"] == "ok"                       # the tool did its work


# ------------------------------------------------------------------ the daily limit of the LLM is used up
@pytest.mark.parametrize("text,seconds", [("try again in 7.5s", 8.5), ("Please try again in 14m3.2s.", 844.2),
                                          ("try again in 1h2m3s", 3724.0), ("try again in 2m", 121.0),
                                          ("try again in 450ms", 5.0), ("rate limit", 5.0)])
def test_wait_the_provider_asks_for(text, seconds):
    from core.llm import _wait_seconds
    assert _wait_seconds(Exception(f"429 {text}"), 0) == pytest.approx(seconds)


def test_daily_limit_stops_with_a_plain_message(session, monkeypatch):
    """Before: the application waited a quarter of an hour, up to eight times, without saying why."""
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    def generate(self, *a, **k):
        raise Exception("RateLimitError: 429 tokens per day (TPD): Limit 200000. Please try again in 14m3.2s.")

    monkeypatch.setattr("smolagents.LiteLLMModel.generate", generate)
    answer = session.handle("Apply association rule mining.")
    assert slept == [] and "about 14 minutes" in answer and "No task agent was started" in answer and "TPD" not in answer
