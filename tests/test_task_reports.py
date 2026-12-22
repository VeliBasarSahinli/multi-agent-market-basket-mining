"""The reports of the task agents: the numbers are written from the tool results, the LLM only adds a comment without
numbers. (No LLM is called. The texts are real reports of the live tests of 1 and 2 December 2026.)"""
import json
import re

import pandas as pd
import pytest
from smolagents import FinalAnswerTool
from test_live_findings import call, final, groq_error, recovered, start

from agents import main_agent, task_agents
from agents.final_results import LABEL
from agents.main_agent import _run_task_agent
from agents.number_check import has_number, unsupported_numbers
from agents.task_reports import BLOCKS, report_block
from core import workspace
from core.config import TASK_AGENT_ORDER
from tools import evaluation, features, filtering, mining, outliers, transformation

FILTER = {"rows_before": 541909, "rows_after": 522504, "rows_removed_total": 19405, "invoices_total": 19773,
          "removed_by_rule": [{"rule": "cancelled invoices", "rows_removed": 9288},
                              {"rule": "duplicate rows", "rows_removed": 5221}],
          "invoices_train": 15818, "invoices_test_holdout": 3955, "distinct_products": 3791, "countries": 38,
          "parameters": {"country": None, "sample_fraction": 1.0, "test_fraction": 0.2, "seed": 42},
          "output_files": ["02_train.parquet", "02_test.parquet"]}


# ------------------------------------------------------------------ the real tools on a small raw file
@pytest.fixture
def pipeline(session, tmp_path, monkeypatch):
    """All tools on a raw Excel file with known contents -> {tool name: result}."""
    monkeypatch.setattr(transformation, "CACHE_DIR", tmp_path / "cache")
    rows = [[f"5{i:05d}", code, name, 1, "2011-03-01 10:00", 2.5, 17850, "United Kingdom"]
            for i in range(60) for code, name in (("10001", "*BOX*  a"), ("10002", "CUP"), ("10003", "tin "))]
    rows += [["600000", f"2{k:04d}", f"THING {k}", 1, "2011-04-01 10:00", 1.0, None, "France"] for k in range(40)]
    rows += [["C70000", "10001", "*BOX* A", -1, "2011-05-01 10:00", 2.5, 17850, "United Kingdom"],      # cancelled
             ["600001", "POST", "POSTAGE", 1, "2011-05-01 10:00", 9.0, 17850, "France"],                # no product
             ["600002", "10002", None, 1, "2011-05-02 10:00", 2.5, None, "France"],                      # filled: CUP
             ["600003", "99999", None, 1, "2011-05-03 10:00", 2.5, None, "France"]]                      # stays missing
    raw = tmp_path / "raw.xlsx"
    pd.DataFrame(rows, columns=list(transformation.COLUMN_NAMES)).to_excel(raw, index=False)
    out = {"load_and_transform": transformation.transform_data(str(raw)),
           "filter_records": filtering.filter_data(test_fraction=0.2),
           "build_baskets": features.build_baskets(),
           "detect_outliers": outliers.detect_outliers(method="iqr", k=3),
           "apply_outlier_decision": outliers.apply_outlier_decision(remove=True),
           "run_algorithms": mining.run_algorithms(min_support=0.5, min_confidence=0.3, repeats=5)}
    out["evaluate_results"] = evaluation.evaluate_results()
    return out


def test_every_tool_that_makes_a_report_has_a_block():
    assert set(BLOCKS) == set().union(*(main for _, _, main in task_agents.TASK_AGENTS.values()))
    assert list(task_agents.TASK_AGENTS) == TASK_AGENT_ORDER


def test_every_number_of_every_report_comes_from_the_tool(pipeline):
    for tool, result in pipeline.items():
        text = report_block(tool, result)
        assert unsupported_numbers(text, [result]) == [] and "None" not in text and "nan" not in text, tool


def test_transformation_report(pipeline):
    text = report_block("load_and_transform", pipeline["load_and_transform"])
    assert "Records: 224 before, 224 after" in text
    assert "Features: 8 before, 12 after (new: is_cancelled, is_adjustment, line_total, invoice_month)" in text
    assert "Missing values before: 2 in description, 42 in customer_id." in text
    assert "Missing descriptions: 1 filled with the most common description of the same stock code, 1 still missing" in text
    assert "Missing customer ids: 42 marked as UNKNOWN" in text
    assert "uniform format (upper case, single spaces): 120 records" in text              # 60 x "*BOX*  a", 60 x "tin "
    assert "Invoice dates: 2011-03-01 to 2011-05-03" in text


def test_filtering_report(pipeline):
    r = pipeline["filter_records"]
    text = report_block("filter_records", r)
    assert "Rows: 224 before, 221 after the filtering (3 removed)" in text
    assert "cancelled invoices (invoice number starts with C): 1;" in text and "missing description: 1;" in text
    assert "not a product (postage, fees, discounts, manual): 1;" in text and "duplicate rows: 0." in text
    assert f"Invoices left: 62 in total = {r['invoices_train']} training + {r['invoices_test_holdout']} hold-out test" in text
    assert r["invoices_test_holdout"] == 12 and "Distinct products left: 43. Countries left: 2." in text
    assert "country all, sample_fraction 1, test_fraction 0.2, seed 42" in text
    assert "country France" in report_block("filter_records", filtering.filter_data(country="France"))


def test_basket_report(pipeline):
    r = pipeline["build_baskets"]
    text = report_block("build_baskets", r)
    train = workspace.read_json("03_baskets.json")["train"]["baskets"]
    assert f"Baskets: 62 in total = {len(train)} training + 12 hold-out test" in text
    assert f"median 3, 95th percentile 3, largest {max(map(len, train))}." in text
    assert f"single item: {sum(len(b) == 1 for b in train)}." in text
    assert "Minimum basket size 1: 0 smaller baskets dropped" in text
    sizes = {"mean": 26.5, "median": 15.0, "p95": 77.0, "max": 1106, "single_item_baskets": 1196}
    assert ("mean 26.5, median 15, 95th percentile 77, largest 1,106. Training baskets with a single item: 1,196."
            in report_block("build_baskets", r | {"basket_size": sizes}))
    assert "\\*BOX\\* A in" in text                                  # the stars of a product name are no Markdown


def test_outlier_reports(pipeline):
    d, a = pipeline["detect_outliers"], pipeline["apply_outlier_decision"]
    text = report_block("detect_outliers", d)
    assert d["summary_text"] in text and "Nothing was removed" in text
    assert "Rule: basket size > Q3 + 3 × IQR = 3 + 3 × 0." in text and "*" not in text.replace("**", "")
    text = report_block("apply_outlier_decision", a)
    assert f"removed: {a['removed_total']} in total = {a['removed_train']} training + {a['removed_test']} hold-out" in text
    assert "Decision about the outliers: removed." in text
    assert f"Baskets left: {a['baskets_train_after']} training, {a['baskets_test_after']} hold-out" in text
    kept = report_block("apply_outlier_decision", outliers.apply_outlier_decision(remove=False))
    assert "kept (no change)" in kept and "Baskets removed: 0 in total = 0 training + 0 hold-out" in kept


def test_mining_and_evaluation_reports(pipeline):
    m, ev = pipeline["run_algorithms"], pipeline["evaluate_results"]
    text = report_block("run_algorithms", m)
    assert f"in at least {m['min_count']} training baskets. Input: 04_baskets_clean.json (" in text
    assert m["min_count"] == -(-m["transactions"] // 2)                      # min support 50 %, rounded up
    assert "Itemsets by length (all algorithms): 3 of length 1, 3 of length 2, 1 of length 3." in text
    assert "runtime = median of 5 runs" in text and "Results & Analysis" not in text
    for a, v in m["algorithms"].items():
        assert f"| {LABEL[a]} | {v['frequent_itemsets']} | {v['rules']} | {v['runtime_seconds']} | " \
               f"{v['peak_memory_mb']} |" in text
    text = report_block("evaluate_results", ev)
    assert "hit rate@5" in text and ev["algorithms"]["eclat"]["holdout"]["hit_rate_result"] in text


@pytest.mark.parametrize("p,significant,expected", [
    (0.0498, True, "Runtime differences: significant at the 0.05 level (Friedman (x): statistic 6.0, p = 0.0498)."),
    (0.4, False, "Runtime differences: not significant at the 0.05 level (Friedman (x): statistic 6.0, p = 0.4000)."),
    (1e-9, True, "p < 0.0001)"), (float("nan"), False, None)])
def test_significance_test_is_reported(pipeline, p, significant, expected):
    ev = pipeline["evaluate_results"] | {"runtime_significance": {
        "test": "Friedman (x)", "statistic": 6.0, "p_value": p, "significant_at_0.05": significant}}
    text = report_block("evaluate_results", ev)
    assert (expected in text) if expected else ("Runtime differences" not in text)
    assert "Runtime differences" not in report_block("evaluate_results", ev | {"runtime_significance": None})


def test_numbers_of_the_reports_pass_the_number_check_of_the_main_agent(pipeline, session):
    """Without results the main agent may copy numbers from the reports: they must not be flagged."""
    session.ctx.tool_history += [{"tool": t, "ok": True, "result": r} for t, r in pipeline.items()]
    for tool, r in pipeline.items():
        assert unsupported_numbers(report_block(tool, r), session.ctx.tool_history) == []


# ------------------------------------------------------------------ the report as a whole
@pytest.fixture
def report(session, monkeypatch):
    """run(text of the LLM or exception, tool results) -> (report for the main agent, event on the Agent Monitor)."""
    def run(written, records, agent="data_filtering"):
        class FakeTaskAgent:
            def run(self, task):
                session.ctx.tool_results[agent] += records
                if isinstance(written, Exception):
                    raise written
                return written
        monkeypatch.setattr(main_agent, "create_task_agent", lambda name, instruction: FakeTaskAgent())
        out = _run_task_agent(session.ctx, agent, "x")
        return json.loads(out), [e for e in session.ctx.events.events if e.kind == "agent_report"][-1]
    return run


OK = {"tool": "filter_records", "ok": True, "result": FILTER}
FAILED = {"tool": "filter_records", "ok": False, "error": "unknown country 'UK'; most common countries: ['France']"}


def test_report_has_the_results_and_the_comment(report):
    r, event = report("The rows were filtered. 77,777 rows were removed.", [OK])
    assert r == {"agent": "data_filtering", "status": "ok", "comment_of_the_agent": "The rows were filtered.",
                 "results_from_tools": report_block("filter_records", FILTER)}
    assert event.text == f"The rows were filtered.\n\n{r['results_from_tools']}"          # GUI = main agent
    assert event.data["status"] == "ok" and event.data["written_by_llm"].endswith("77,777 rows were removed.")
    assert event.data["tool_results"][0]["result"] == FILTER


def test_report_without_a_usable_comment(report):
    r, event = report("**Rows:** 522,504", [OK])
    assert r["comment_of_the_agent"] == "" and event.text == r["results_from_tools"]


def test_last_result_counts_and_an_earlier_error_does_not(report):
    r, _ = report("Done.", [FAILED, OK | {"result": FILTER | {"rows_after": 1}}, OK])
    assert r["status"] == "ok" and "522,504 after" in r["results_from_tools"] and "errors" not in r
    r, _ = report("Done.", [OK, FAILED])
    assert r["status"] == "ok"


def test_failed_tool(report, session):
    r, event = report("All 522,504 rows were filtered. The tool did not know the country.", [FAILED])
    assert r == {"agent": "data_filtering", "status": "failed", "errors": [FAILED["error"]],
                 "comment_of_the_agent": "The tool did not know the country."}
    assert event.data["status"] == "failed" and "522,504" not in event.text and f"Error: {FAILED['error']}" in event.text
    assert session.ctx.events.agent_status["data_filtering"]["status"] == "failed"


def test_agent_that_did_not_run_its_tool(report):
    r, event = report("All rows were filtered.", [{"tool": "preview_table", "ok": True, "result": {"shape": [541909, 12]}}])
    assert r["status"] == "failed" and r["errors"] == ["the agent did not run its tool"] and "541,909" not in event.text


@pytest.mark.parametrize("records,status", [([OK], "ok"), ([], "failed")])
@pytest.mark.parametrize("error,reason", [(groq_error(""), "no usable answer"),
                                          (Exception("GroqException 429 rate limit reached"), "rate limit")])
def test_llm_stopped(report, error, reason, records, status):
    r, event = report(error, records)
    assert r["status"] == status and reason in r["comment_of_the_agent"] and reason in event.text
    assert "Groq" not in event.text and ("522,504" in event.text) == (status == "ok")


def test_comment_is_short(report):
    r, _ = report("The rows were filtered. " * 200, [OK])
    assert r["comment_of_the_agent"] == " ".join(["The rows were filtered."] * 3)         # at most three sentences
    r, _ = report("The rows were filtered and " * 200 + "split.", [OK])
    assert len(r["comment_of_the_agent"]) == 600                                         # and at most 600 characters


def test_report_is_sent_as_readable_text(report, session):
    """No \\uXXXX codes: they cost tokens of the main agent's LLM."""
    report("The café data – all rows – were filtered.", [OK])
    assert "The café data – all rows – were filtered." in _run_task_agent(session.ctx, "data_filtering", "x")


# ------------------------------------------------------------------ real reports with wrong labels
WRONG = [
    "- Missing values: 1 454 `Description` rows imputed (1 344 filled, 110 remain); 135 080 `CustomerID` rows.",
    "Text fields were normalised, 131,125 distinct descriptions were retained, and four new columns were added.",
    "**Data cleaning**: Descriptions were normalised (131,125 unique values).",
    "This flagged **41** outliers in the training set (2.59 % of baskets).",
    "Hold‑out hit rate (top 5 rules, 3 000 sample baskets): 0.141 (14.1 %) for all algorithms.",
    "**Evaluation Summary (top 10 rules per algorithm)**",
    "The basket creation produced 19,773 invoices (9,887 training + 9,886 hold‑out).",
    "Fifty-seven baskets were flagged.", "Eclat was three times faster than Apriori.",
]


@pytest.mark.parametrize("text", WRONG)
def test_wrong_labels_of_the_live_tests_reach_nobody(report, text):
    r, event = report(f"{text}\nThe step was finished.", [OK])
    assert r["comment_of_the_agent"] == "The step was finished." and not has_number(r["comment_of_the_agent"])
    assert event.text == f"The step was finished.\n\n{report_block('filter_records', FILTER)}"


# ------------------------------------------------------------------ the real smolagents task agent, scripted model
@pytest.fixture
def scripted_agent(session, monkeypatch):
    def run(steps, agent="outlier_detection", instruction="Phase detect: iqr, k=1.5"):
        steps = list(steps)
        original = task_agents.create_task_agent

        def create(name, instruction):
            a = original(name, instruction)
            a.model.generate = lambda *x, **k: steps.pop(0)
            return a
        monkeypatch.setattr(main_agent, "create_task_agent", create)
        out = json.loads(_run_task_agent(session.ctx, agent, instruction))
        assert not steps, f"{len(steps)} scripted steps were not used"
        return out
    return run


DETECT = call("detect_outliers", method="iqr", k=1.5)


def test_numbers_in_the_text_cost_no_extra_llm_call(scripted_agent):
    r = scripted_agent([DETECT, final("77,777 outliers were found. Large baskets were flagged.")])
    assert r["status"] == "ok" and r["comment_of_the_agent"] == "Large baskets were flagged."
    assert "10 of 40 baskets (25.00%)" in r["results_from_tools"]


def test_report_before_the_tool_was_called_is_rejected_once(scripted_agent, session):
    r = scripted_agent([final("Now the tool is called."), DETECT, final("Large baskets were flagged.")])
    assert r["status"] == "ok"
    assert any("has not called its tool" in e.text for e in session.ctx.events.events if e.kind == "info")


def test_agent_that_insists_is_not_kept_in_a_loop(scripted_agent):
    r = scripted_agent([final("Done."), final("Done.")])
    assert r == {"agent": "outlier_detection", "status": "failed", "errors": ["the agent did not run its tool"],
                 "comment_of_the_agent": "Done."}


def test_agent_may_stop_after_a_tool_error(scripted_agent):
    r = scripted_agent([call("detect_outliers", method="magic", k=1.5), final("The method is unknown.")])
    assert r["status"] == "failed" and "method must be one of" in r["errors"][0]
    assert r["comment_of_the_agent"] == "The method is unknown."


def test_text_after_the_last_allowed_step_is_filtered_too(scripted_agent):
    """smolagents asks for a last answer without calling the final_answer_checks."""
    r = scripted_agent([DETECT] * 5 + [_text("99,999 outliers. It was finished.")])
    assert r["status"] == "ok" and "99,999" not in json.dumps(r) and r["comment_of_the_agent"] == "It was finished."


def _text(text):
    from smolagents.models import ChatMessage, MessageRole
    return ChatMessage(role=MessageRole.ASSISTANT, content=text, tool_calls=None)


def test_refused_removal_says_why(scripted_agent, session):
    task_agents.detect_outliers(method="iqr", k=1.5)
    r = scripted_agent([call("apply_outlier_decision", remove=True), final("It was not allowed.")],
                       instruction="Phase apply: remove=true")
    assert r["status"] == "failed" and "has not approved outlier removal" in r["errors"][0]
    session.ctx.approvals["outlier_removal"] = True
    r = scripted_agent([call("apply_outlier_decision", remove=False), final("It was refused.")],
                       instruction="Phase apply: remove=false")
    assert r["status"] == "failed" and "call the tool with remove=true" in r["errors"][0]
    assert not (workspace.root() / "04_baskets_clean.json").exists()


# ------------------------------------------------------------------ the limit named by a tool is no invented number
@pytest.fixture
def too_low(session, monkeypatch):
    """Returns run(message, answers of the LLM, *values of min_support the task agent tries) -> answer for the user."""
    session.ctx.approvals["plan"] = True

    def run(message, answers, *values):
        class FakeTaskAgent:
            def run(self, task):
                for v in values:
                    with pytest.raises(ValueError):
                        task_agents.run_algorithms(min_support=v)
                return "It was refused."
        monkeypatch.setattr(main_agent, "create_task_agent", lambda name, instruction: FakeTaskAgent())
        steps = [start("algorithm_execution")] * bool(values) + [final(a) for a in answers]
        session.agent.model.generate = lambda *a, **k: steps.pop(0)
        answer = session.handle(message)
        assert not steps
        return answer
    return run


# with a task agent the first answer is sent back by the workflow check, so every answer is given twice
@pytest.mark.parametrize("text", ["Too low: use at least 0.002.", "0.1 % is too low: use at least 0.2 %."])
def test_limit_of_the_tool_is_not_flagged(too_low, text):
    answer = too_low("Use minimum support 0.1%.", [text] * 2, 0.001)
    assert answer.startswith(text) and "Not verified" not in answer


def test_invented_limit_is_still_flagged(too_low):
    answer = too_low("Use minimum support 0.1%.", ["Too low: use at least 0.0357."] * 3, 0.001)
    assert "Not verified: 0.0357" in answer


def test_error_of_an_earlier_request_is_no_source(too_low):
    too_low("Use minimum support 0.1%.", ["Too low."] * 2, 0.001)
    assert "Not verified: 0.002" in too_low("Hello", ["The limit is 0.002."] * 2)


def test_value_the_user_did_not_approve_is_no_source(too_low, session):
    session.ctx.approved_plan = {"text": "algorithm_execution (min_support=0.01)", "at": 0}
    answer = too_low("Run the last two agents again.", ["It ran with 0.0357."] * 3, 0.0357)
    assert session.ctx.tool_errors == [] and "Not verified: 0.0357" in answer


# ------------------------------------------------------------------ prompts and short texts
def test_prompts_ask_for_words_only():
    from agents.prompts import TASK_AGENT_COMMON, TASK_AGENT_INSTRUCTIONS
    assert "WITHOUT any number" in TASK_AGENT_COMMON and "added to the report automatically" in TASK_AGENT_COMMON
    assert not re.search(r"key numbers|median lift|rows before/after|statistics", TASK_AGENT_COMMON + str(TASK_AGENT_INSTRUCTIONS))


def test_example_of_the_prompt_would_be_shown():
    from agents.final_results import own_words
    from agents.prompts import TASK_AGENT_COMMON
    example = re.search(r'\(e\.g\. "(.+?)"\)', TASK_AGENT_COMMON, re.S).group(1)
    assert own_words(example) == example


TASK_TOOLS = [task_agents.build_baskets, FinalAnswerTool()]


@pytest.mark.parametrize("text", ["Baskets were built.", "The outliers were kept.", "All done without problems!"])
def test_short_complete_sentence_of_a_task_agent_is_a_report(text):
    assert recovered(text, TASK_TOOLS) == ("final_answer", {"answer": text})
    assert recovered(text) is None                                  # the main agent has to answer with a tool call


@pytest.mark.parametrize("text", ["", "We", "We must", "We must.", "Baskets", "Baskets were built", "Now we call it.", "..."])
def test_fragments_of_a_task_agent_are_retried(text):
    assert recovered(text, TASK_TOOLS) is None


def test_no_significance_test_with_the_default_number_of_runs(pipeline):
    """Three timed runs are too few: "not significant" would only say that the test has no power."""
    mining.run_algorithms(min_support=0.5, min_confidence=0.3)
    assert evaluation.evaluate_results()["runtime_significance"] is None
    assert "evaluate_results" in pipeline and pipeline["evaluate_results"]["runtime_significance"] is not None
