"""Screen 2 – Workflow Runner & Agent Monitor.

Enter the task in natural language, answer the main agent's questions, follow which task agent
is running, the messages between the main agent and the task agents, and every LLM call.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from core.config import DISABLED_AGENTS, MAIN_MODEL, TASK_AGENT_ORDER, TASK_MODEL
from gui import style
from gui.session import get_session, new_session

# what an agent will produce: shown on its card before its first run
OUTPUTS = {
    "data_transformation": "→ clean table",
    "data_filtering": "→ training + hold-out rows",
    "feature_extraction": "→ one basket per invoice",
    "outlier_detection": "→ baskets after your decision",
    "algorithm_execution": "→ itemsets and rules",
    "evaluation": "→ comparison of the three",
}
EXAMPLES = [
    "Apply association rule mining to the Online Retail dataset with Apriori, Eclat and FP-Growth, minimum "
    "support 1% and minimum confidence 0.3. Remove abnormal baskets and compare the three algorithms.",
    "Run the whole workflow on a 10% sample of the invoices (minimum support 1%) and keep the outliers.",
]
FOLLOW_UPS = [
    "Lower the minimum support to 0.5% and run only the last two agents again.",
    "Run the last two agents again with minimum confidence 0.5.",
]

REFRESH = 1.5      # seconds between two refreshes of the live parts
# The live parts are fragments that refresh themselves. A button inside one of them only refreshes that fragment
# (st.rerun(scope="fragment")). Whole-page reruns from inside the fragments were the most likely cause of a blank
# browser page in two live sessions of 6 December 2026.


def _t(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def render() -> None:
    style.page_title("Workflow Runner & Agent Monitor",
                     "Describe the task in your own words. The main agent plans it, asks for your approval and runs the "
                     "task agents.")
    session = get_session()

    with st.sidebar:
        st.markdown("**Session**")
        st.caption(f"Main agent: `{MAIN_MODEL}`  \nTask agents: `{TASK_MODEL}`  \nLog: `logs/{session.events.session}`")
        if DISABLED_AGENTS:
            st.warning(f"Switched off: {', '.join(sorted(DISABLED_AGENTS))}")
        if st.button("New session", width="stretch", help="Forget the conversation (workspace files stay)"):
            if get_session().busy:
                st.toast("A workflow is running: start a new session when it has finished.")
            else:
                new_session()
                st.rerun()

    # The parts below refresh themselves while the workflow runs; the input box stays outside of them, so a text that is
    # being typed is never touched by a refresh.
    live = st.fragment(run_every=REFRESH)
    live(_pipeline)()
    chat_col, msg_col = st.columns(2, gap="large")
    with chat_col:
        st.subheader("Conversation with the main agent")
        live(_conversation)()
        prompt = st.chat_input("Describe the task (dataset, algorithms, parameters) or answer the main agent ...")
        if prompt:
            session.send(prompt)
            st.rerun()
    with msg_col:
        st.subheader("Messages between the agents")
        live(_messages)()
    live(_logs)()


def _pipeline() -> None:
    """Which agent is running, the status of each task, the progress of the workflow."""
    session = get_session()
    _, status, running = session.events.snapshot()
    style.pipeline(status, TASK_AGENT_ORDER, OUTPUTS)
    enabled = [a for a in TASK_AGENT_ORDER if a not in DISABLED_AGENTS]
    done = sum(status[a]["status"] in ("done", "skipped") for a in enabled)
    now = (style.AGENT_TITLES.get(running, running) if running else
           "nothing, the main agent waits for your answer" if session.pending_question else "Main agent" if session.busy else "nothing")
    st.progress(done / len(enabled), text=f"{done} of {len(enabled)} task agents finished · running now: **{now}**")


def _send_buttons(session, texts: list[str], key: str) -> None:
    for i, text in enumerate(texts):
        if st.button(text, key=f"{key}{i}", width="stretch"):
            session.send(text)
            st.rerun(scope="fragment")


def _conversation() -> None:
    """The chat with the main agent: requests, plan and outlier questions, answers, final results."""
    session = get_session()
    events, _, _ = session.events.snapshot()
    pending = session.pending_question
    if pending:
        st.info("The main agent is waiting for your answer: use the buttons or type it below the conversation.")
        if pending.get("approval_key"):
            b1, b2, _ = st.columns([1, 1, 2])
            if b1.button("✅ Approve", type="primary", key=f"yes{len(events)}", width="stretch"):
                session.approve(True)
                st.rerun(scope="fragment")
            if b2.button("❌ Reject", key=f"no{len(events)}", width="stretch"):
                session.approve(False)
                st.rerun(scope="fragment")
    box = st.container(height=430, autoscroll=True)
    if not events:
        with box:
            st.markdown("**Start with an example** (or type your own task below):")
            _send_buttons(session, EXAMPLES, "ex")
    for e in events:
        if e.kind == "chat_user":
            box.chat_message("user", avatar="🧑").write(e.text)
        elif e.kind == "answer":
            box.chat_message("user", avatar="🧑").write(e.text)
            if e.data.get("approval_key") and e.data.get("approved") is None:
                box.caption("❓ Not a clear yes or no: nothing was approved, the main agent will ask again.")
        elif e.kind == "question":
            box.chat_message("assistant", avatar="🧭").markdown(f"**Question**\n\n{e.text}")   # a plan list starts a line
        elif e.kind == "chat_main":
            box.chat_message("assistant", avatar="🧭").markdown(e.text)
        elif e.kind == "agent_start":
            box.caption(f"{_t(e.time)} → started **{style.AGENT_TITLES.get(e.agent, e.agent)}**")
        elif e.kind == "agent_report":
            box.caption(f"{_t(e.time)} ← report from **{style.AGENT_TITLES.get(e.agent, e.agent)}**: "
                        f"{e.data.get('status')}")
        elif e.kind == "rate_limit":
            box.caption(f"{_t(e.time)} ⏱ {e.agent}: {e.text}")

    if session.busy and not pending:
        st.caption("The workflow is running ...")
    elif not session.busy and events and events[-1].kind == "chat_main" and any(e.kind == "agent_report" for e in events):
        st.caption("Ask for a change in your own words, for example:")
        _send_buttons(session, FOLLOW_UPS, f"fu{len(events)}")


def _messages() -> None:
    """Start messages and reports; a report is the same text as the main agent gets."""
    events, _, _ = get_session().events.snapshot()
    box = st.container(height=560, autoscroll=True)
    messages = [e for e in events if e.kind in ("agent_start", "agent_report")]
    if not messages:
        box.caption("The start message of the main agent and the report of the task agent appear here for every task.")
    for e in messages:
        with box.container(border=True):
            if e.kind == "agent_start":
                style.message_head(_t(e.time), "main_agent", e.agent, "start message", "start")
                st.code(e.text, language=None, wrap_lines=True)
            else:
                ok = e.data.get("status") == "ok"
                style.message_head(_t(e.time), e.agent, "main_agent", f"report: {e.data.get('status')}",
                                   "ok" if ok else "failed")
                st.markdown(e.text)
                with st.expander("Full tool results (the numbers come from here)"):
                    for r in e.data.get("tool_results") or []:
                        st.markdown(f"`{r['tool']}`" + (f" failed: {r['error']}" if r.get("error") else ""))
                        if r.get("result") is not None:
                            st.json(r["result"], expanded=1)


def _logs() -> None:
    session = get_session()
    events, status, _ = session.events.snapshot()
    t1, t2, t3, t4 = st.tabs(["Agent totals", "Tool calls", "LLM calls", "Errors & waits"])
    with t1:
        _totals(status)
    with t2:
        rows = [{"time": _t(e.time), "agent": e.agent, "call": e.text} for e in events if e.kind == "tool_call"]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.caption("No tool calls yet.")
    with t3:
        _llm_calls(session, events)
    with t4:
        rows = [{"time": _t(e.time), "agent": e.agent, "kind": e.kind, "text": e.text}
                for e in events if e.kind in ("error", "rate_limit", "info")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.caption("Nothing yet.")


def _totals(status: dict) -> None:
    rows = []
    for i, name in enumerate(["main_agent"] + TASK_AGENT_ORDER):
        s = status[name]
        rows.append({"agent": name if i == 0 else f"{i}. {name}", "status": s["status"], "runs": s["runs"],
                     "time (s)": round(style.seconds_so_far(s), 1), "tools (s)": round(s["tool_seconds"], 1),
                     "LLM calls": s["llm_calls"], "LLM (s)": round(s["llm_seconds"], 1),
                     "input tokens": s["input_tokens"], "output tokens": s["output_tokens"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("The time of the main agent is the whole workflow (with its task agents and the waits for the free LLM "
               "tier), without the time it waited for your answers. Tokens as reported by the provider, which reports none "
               "for a malformed answer that was repaired.")


def _llm_calls(session, events: list) -> None:
    calls = [e for e in events if e.kind == "llm_call"]
    if not calls:
        st.caption("No LLM calls yet.")
        return
    st.dataframe(pd.DataFrame([{"time": _t(e.time), "agent": e.agent, "seconds": e.data.get("seconds"),
                                "input tokens": e.data.get("input_tokens"), "output tokens": e.data.get("output_tokens"),
                                "answer (next action)": e.text[:160]} for e in calls]), hide_index=True, width="stretch")
    log_file = session.events.dir / "llm_calls.jsonl"
    if log_file.exists():
        records = [json.loads(line) for line in log_file.read_text().splitlines()]
        idx = st.number_input("Show the full messages of LLM call #", 1, len(records), len(records))
        st.json(records[int(idx) - 1], expanded=False)
