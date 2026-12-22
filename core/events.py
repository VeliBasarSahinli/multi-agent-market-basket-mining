"""Run log shared by the agents, the CLI and the GUI.

Everything that happens is an *event*: chat messages, plan/approval questions, start
messages and reports between the main agent and the task agents, tool calls, and every
LLM call (agent, messages sent, answer, duration, tokens).  Events are kept in memory for
the GUI and appended to  logs/<session>/events.jsonl  and  logs/<session>/llm_calls.jsonl.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .config import LOGS, TASK_AGENT_ORDER


@dataclass
class Event:
    kind: str            # chat_user | chat_main | question | answer | agent_start | agent_report |
                         # tool_call | llm_call | rate_limit | error | info
    agent: str = ""
    text: str = ""
    data: dict = field(default_factory=dict)
    time: float = field(default_factory=time.time)


class EventLog:
    def __init__(self, session_name: str | None = None):
        self.session = session_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir: Path = LOGS / self.session
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.events: list[Event] = []
        self.agent_status = {name: self._fresh_status() for name in TASK_AGENT_ORDER}
        self.agent_status["main_agent"] = self._fresh_status()
        self.running_agent: str | None = None

    @staticmethod
    def _fresh_status() -> dict:
        return {"status": "waiting", "runs": 0, "seconds": 0.0, "llm_calls": 0, "llm_seconds": 0.0,
                "tool_seconds": 0.0, "input_tokens": 0, "output_tokens": 0}

    # ---- writing -----------------------------------------------------------
    def emit(self, kind: str, agent: str = "", text: str = "", **data) -> Event:
        ev = Event(kind=kind, agent=agent, text=text, data=data)
        with self._lock:
            self.events.append(ev)
            with open(self.dir / "events.jsonl", "a") as f:
                f.write(json.dumps(asdict(ev), default=str) + "\n")
        return ev

    def log_llm_call(self, agent: str, model: str, messages: list, answer: dict, seconds: float,
                     input_tokens: int, output_tokens: int, error: str | None = None) -> None:
        record = {"time": time.time(), "agent": agent, "model": model, "seconds": round(seconds, 3),
                  "input_tokens": input_tokens, "output_tokens": output_tokens,
                  "messages_sent": messages, "answer": answer, "error": error}
        with self._lock:
            with open(self.dir / "llm_calls.jsonl", "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
            st = self.agent_status.setdefault(agent, self._fresh_status())
            st["llm_calls"] += 1
            st["llm_seconds"] += seconds
            st["input_tokens"] += input_tokens
            st["output_tokens"] += output_tokens
        summary = answer.get("tool_calls") or answer.get("content") or error or ""
        self.emit("llm_call", agent, str(summary)[:300], seconds=round(seconds, 2), model=model,
                  input_tokens=input_tokens, output_tokens=output_tokens, error=error)

    def set_status(self, agent: str, status: str) -> None:
        with self._lock:
            st = self.agent_status.setdefault(agent, self._fresh_status())
            previous, st["status"] = st["status"], status
            if status == "running":
                self.running_agent = agent
                if previous != "waiting for user":    # going on after a question to the user is not a new run
                    st["runs"] += 1
                st["_started"] = time.time()
            elif "_started" in st:
                st["seconds"] += time.time() - st.pop("_started")
                if self.running_agent == agent:
                    self.running_agent = None

    def add_tool_seconds(self, agent: str, seconds: float) -> None:
        with self._lock:
            self.agent_status.setdefault(agent, self._fresh_status())["tool_seconds"] += seconds

    # ---- reading (GUI) ----------------------------------------------------------
    def snapshot(self) -> tuple[list[Event], dict, str | None]:
        with self._lock:
            return list(self.events), json.loads(json.dumps(self.agent_status)), self.running_agent
