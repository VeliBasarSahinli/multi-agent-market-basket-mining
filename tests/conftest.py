"""Shared test fixtures."""
import pytest

from agents.main_agent import Orchestrator
from agents.user_channel import ScriptedChannel
from core import workspace
from core.events import EventLog


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """The tests never call the real LLM: it would cost API quota and the result would be random."""
    called = []

    def generate(self, *args, **kwargs):
        called.append(self.model_id)
        raise AssertionError("a test called the real LLM")

    monkeypatch.setattr("smolagents.LiteLLMModel.generate", generate)
    yield
    assert not called, "a test called the real LLM"


@pytest.fixture
def session(tmp_path, monkeypatch):
    """An Orchestrator with its own log folder and workspace (no LLM is called unless a test runs the agent)."""
    monkeypatch.setattr("core.events.LOGS", tmp_path / "logs")
    workspace.use(tmp_path / "ws")
    baskets = {"train": {"invoices": [f"T{i}" for i in range(40)],
                         "baskets": [["A", "B"]] * 30 + [["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"] * 3] * 10},
               "test": {"invoices": ["X1", "X2"], "baskets": [["A", "B"], ["A"]]}}
    workspace.write_json("03_baskets.json", baskets)
    o = Orchestrator(EventLog("test"), ScriptedChannel(["yes"]))
    yield o
    workspace.use(workspace.WORKSPACE)
