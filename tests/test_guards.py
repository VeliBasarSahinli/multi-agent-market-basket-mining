"""Rules that are enforced in code (no LLM is called in these tests)."""
import json

import pytest

from agents.main_agent import ask_user, start_task_agent
from agents.number_check import unsupported_numbers
from agents.task_agents import apply_outlier_decision, detect_outliers
from agents.user_channel import parse_approval
from core.llm import _recover_failed_generation

# the `session` fixture is in conftest.py


def test_no_task_agent_before_plan_approval(session):
    report = json.loads(start_task_agent(agent_name="evaluation", instruction="evaluate"))
    assert report["status"] == "failed" and "plan" in report["error"]


def test_prerequisite_file_is_checked(session):
    session.ctx.approvals["plan"] = True
    report = json.loads(start_task_agent(agent_name="evaluation", instruction="evaluate"))
    assert report["status"] == "failed" and "algorithm_execution" in report["error"]


def test_outlier_question_needs_a_detection_first(session):
    reply = json.loads(ask_user(question="Remove outliers?", approval_key="outlier_removal"))
    assert "error" in reply and "approved" not in session.ctx.approvals


def test_removal_needs_approval_and_detection_resets_it(session):
    with pytest.raises(Exception, match="approved"):
        apply_outlier_decision(remove=True)
    session.ctx.approvals["outlier_removal"] = True
    detect_outliers(method="iqr", k=1.5)                 # a new detection ...
    assert "outlier_removal" not in session.ctx.approvals  # ... invalidates the old approval
    with pytest.raises(Exception, match="approved"):
        apply_outlier_decision(remove=True)
    reply = json.loads(ask_user(question="10 outliers, remove?", approval_key="outlier_removal"))
    assert reply["approved"] is True
    result = json.loads(apply_outlier_decision(remove=True))
    assert result["removed_train"] == 10


def test_keeping_the_data_needs_no_approval(session):
    detect_outliers(method="iqr", k=1.5)
    assert json.loads(apply_outlier_decision(remove=False))["removed_train"] == 0


@pytest.mark.parametrize("answer,expected", [("Yes, start.", True), ("evet", True), ("tamam, kaldır", True),
                                             ("no", False), ("hayır, kaldırma", False), ("keep them", False)])
def test_parse_approval(answer, expected):
    assert parse_approval(answer) is expected


def test_number_check():
    sources = [{"result": {"outliers_train": 561, "share": 0.0355, "baskets": 15818}}]
    assert unsupported_numbers("561 of 15,818 baskets (3.6 %)", sources) == []
    assert unsupported_numbers("5,618 of 15,818 baskets", sources) == ["5618"]


class _Tool:
    def __init__(self, name):
        self.name = name


def test_recover_failed_generation():
    tools = [_Tool("run_algorithms"), _Tool("final_answer")]
    text = ('GroqException - {"error":{"message":"x","code":"tool_use_failed","failed_generation":'
            '"{\\"name\\": \\"answer\\", \\"arguments\\": **Summary**: 955 itemsets and 711 rules were found.\\"}"}}')
    msg = _recover_failed_generation(Exception(text), tools)
    assert msg.tool_calls[0].function.name == "final_answer"
    assert "955 itemsets" in msg.tool_calls[0].function.arguments["answer"]
    short = 'GroqException - {"error":{"code":"output_parse_failed","failed_generation":"We"}}'
    assert _recover_failed_generation(Exception(short), tools) is None
