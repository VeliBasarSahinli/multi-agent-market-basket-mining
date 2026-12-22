"""One workflow session shared by all browser tabs of the GUI.

The main agent runs in a background thread so the GUI stays responsive and can show progress
in real time. When the main agent asks a question, the thread waits in GUIChannel.ask()
until the user answers in the Workflow Runner screen.
"""
from __future__ import annotations

import threading

import streamlit as st

from agents.main_agent import Orchestrator
from agents.user_channel import GUIChannel
from core.events import EventLog


class WorkflowSession:
    def __init__(self):
        self.events = EventLog()
        self.channel = GUIChannel()
        self.orchestrator = Orchestrator(self.events, self.channel)
        self.thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    @property
    def pending_question(self) -> dict | None:
        return self.channel.pending

    def send(self, text: str) -> None:
        """A message from the user: an answer to a pending question, or a new request."""
        if self.pending_question:
            self.channel.answer(text)
        elif not self.busy:
            self.thread = threading.Thread(target=self.orchestrator.handle, args=(text,), daemon=True)
            self.thread.start()

    def approve(self, yes: bool) -> None:
        if self.pending_question:
            self.channel.answer("Yes, approved." if yes else "No, not approved.", approved=yes)


@st.cache_resource
def _holder() -> dict:
    return {"session": None}


def get_session() -> WorkflowSession:
    holder = _holder()
    if holder["session"] is None:
        holder["session"] = WorkflowSession()
    return holder["session"]


def new_session() -> WorkflowSession:
    holder = _holder()
    old = holder["session"]
    if old is not None and old.busy:
        return old
    holder["session"] = WorkflowSession()
    return holder["session"]
