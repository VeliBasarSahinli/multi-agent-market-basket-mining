"""A scripted language model for the tests of the whole application (no API call, no quota, always the same answers).

It stands where the real LLM stands (smolagents.LiteLLMModel.generate), so everything else is the real code: the agents,
their tools, the approvals, the checks, the log and the GUI.
"""
from __future__ import annotations

import itertools

import pandas as pd
from smolagents.models import (ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, TokenUsage)

_ids = itertools.count()
PLAN = ("My plan: 1. data_transformation 2. data_filtering (sample_fraction=1, test_fraction=0.2) 3. feature_extraction "
        "4. outlier_detection (method=iqr, k=3) 5. algorithm_execution (min_support=0.05, min_confidence=0.3) "
        "6. evaluation. Shall I start?")


def call(name: str, **arguments) -> ChatMessage:
    """The answer of the LLM: one tool call."""
    return ChatMessage(role=MessageRole.ASSISTANT, content=None, token_usage=TokenUsage(input_tokens=10, output_tokens=5),
                       tool_calls=[ChatMessageToolCall(id=f"call{next(_ids)}", type="function",
                                                       function=ChatMessageToolCallFunction(name=name, arguments=arguments))])


def start(agent: str, instruction: str = "Do your task.") -> ChatMessage:
    return call("start_task_agent", agent_name=agent, instruction=instruction)


def ask(key: str, question: str = "Shall I remove them?") -> ChatMessage:
    return call("ask_user", question=PLAN if key == "plan" else question, approval_key=key)


def finish(text: str = "All algorithms found the same itemsets. Their speed is compared below.") -> ChatMessage:
    return call("final_answer", answer=text)


def full_workflow(remove: bool = True) -> list[ChatMessage]:
    return [ask("plan"), start("data_transformation"), start("data_filtering"), start("feature_extraction"),
            start("outlier_detection", "Phase detect: method=iqr, k=3"), ask("outlier_removal"),
            start("outlier_detection", f"Phase apply: remove={str(remove).lower()}"), start("algorithm_execution"),
            start("evaluation"), finish()]


class FakeLLM:
    """main: the answers of the main agent, in order. task: {agent: [answers]}; without an entry the agent calls its tool
    with the parameters of the plan and reports."""

    def __init__(self, main: list[ChatMessage], task: dict[str, list[ChatMessage]] | None = None):
        self.main, self.task, self.seen = list(main), task or {}, []

    def generate(self, model, messages, **kwargs) -> ChatMessage:
        agent = model.agent_name
        self.seen.append((agent, [m if isinstance(m, dict) else m.dict() for m in messages]))
        if agent == "main_agent":
            return self.main.pop(0)
        if self.task.get(agent):
            return self.task[agent].pop(0)
        model.fake_steps = getattr(model, "fake_steps", 0) + 1            # every start has a new agent with a new model
        if model.fake_steps > 1:
            return finish("The task was done. 77,777 rows were invented by the model.")
        tools = [t.name for t in kwargs.get("tools_to_call_from") or []]
        return {
            "data_transformation": lambda: call("load_and_transform", raw_path=""),
            "data_filtering": lambda: call("filter_records", sample_fraction=1.0, test_fraction=0.2),
            "feature_extraction": lambda: call("build_baskets"),
            "outlier_detection": lambda: (call("detect_outliers", method="iqr", k=3) if "detect_outliers" in tools else
                                          call("apply_outlier_decision", remove="remove=true" in str(messages))),
            "algorithm_execution": lambda: call("run_algorithms", min_support=0.05, min_confidence=0.3),
            "evaluation": lambda: call("evaluate_results"),
        }[agent]()


def small_shop() -> pd.DataFrame:
    """A raw table like the real one (same columns, same kinds of dirt): 400 invoices, 12 products, 10 huge baskets."""
    rows = []
    for i in range(400):
        items = [1, 2] if i % 2 else [3, 4, 5]
        items += [6] if i % 3 == 0 else []
        items = list(range(1, 60)) if i % 40 == 0 else items
        for item in items:
            rows.append([f"{500000 + i}", f"{10000 + item}", f"product  {item} " if i % 5 else f"PRODUCT {item}", 2,
                         pd.Timestamp("2011-03-01") + pd.Timedelta(hours=i), 1.5,
                         None if i % 4 == 0 else 12000.0 + i, "United Kingdom" if i % 10 else "France"])
    rows += [["C500001", "10001", "PRODUCT 1", -2, pd.Timestamp("2011-03-01"), 1.5, 12001.0, "United Kingdom"],
             ["500003", "POST", "POSTAGE", 1, pd.Timestamp("2011-03-01"), 9.0, 12003.0, "United Kingdom"],
             ["500005", "10001", "PRODUCT 1", 1, pd.Timestamp("2011-03-01"), 0.0, 12005.0, "United Kingdom"],
             ["500007", "10001", None, 1, pd.Timestamp("2011-03-01"), 2.0, 12007.0, "United Kingdom"],
             rows[1], rows[1]]
    return pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
                                       "CustomerID", "Country"])
