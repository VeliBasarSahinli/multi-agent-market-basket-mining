"""State shared by the agents of one session (one user conversation).

The tools are plain functions, so they reach the session through `current()`.
Only one workflow runs at a time, which keeps this simple.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.events import EventLog

from .user_channel import UserChannel


@dataclass
class RunContext:
    events: EventLog
    channel: UserChannel
    approvals: dict[str, bool] = field(default_factory=dict)      # "plan", "outlier_removal"
    tool_results: dict[str, list[dict]] = field(default_factory=dict)  # agent -> tool results of its current run
    tool_history: list[dict] = field(default_factory=list)        # every tool result of the session, never reset
    tool_errors: list[str] = field(default_factory=list)          # errors of the tools in the current request
    history_at: int = 0                                           # len(tool_history) when the current request started
    running_agent: str | None = None
    approved_plan: dict | None = None                             # {"text": plan, "at": index of the answer event}
    started: list[str] = field(default_factory=list)              # task agents started for the current user request
    finish_rejected: int = -1                                     # len(started) when a final answer was rejected
    earlier: list[dict] = field(default_factory=list)             # earlier requests: request, agents, answer, results


_current: RunContext | None = None


def set_current(ctx: RunContext) -> None:
    global _current
    _current = ctx


def current() -> RunContext:
    if _current is None:
        raise RuntimeError("no active session: create an Orchestrator first")
    return _current
