"""Look of the GUI: one style sheet and the small HTML blocks used by the three screens.

Colours are translucent or inherited, so the same CSS works in the light and in the dark theme. A status is always
written as a word too, never shown by its colour alone.
"""
from __future__ import annotations

import time
from html import escape

import streamlit as st

AGENT_TITLES = {
    "main_agent": "Main agent",
    "data_transformation": "Data Transformation",
    "data_filtering": "Data Filtering",
    "feature_extraction": "Feature Extraction",
    "outlier_detection": "Outlier Detection",
    "algorithm_execution": "Algorithm Execution",
    "evaluation": "Evaluation",
}
# status in the event log -> (CSS class, word on the card)
STATUS = {
    "waiting": ("idle", "waiting"),
    "running": ("run", "running"),
    "waiting for user": ("ask", "waiting for your answer"),
    "done": ("ok", "done"),
    "failed": ("bad", "failed"),
    "skipped": ("off", "switched off"),
}

CSS = """
<style>
.block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1560px;}
h1, h2, h3 {letter-spacing: -0.01em;}

/* sidebar navigation: the radio looks like a menu */
[data-testid="stSidebar"] [role="radiogroup"], [data-testid="stSidebar"] [role="radiogroup"] > div {width: 100%;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .2rem;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {padding: .5rem .75rem; border-radius: .6rem; width: 100%;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background: rgba(31,78,121,.08);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background: rgba(31,78,121,.15);}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {font-weight: 600;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}

/* page title */
.pg-title {font-size: 1.6rem; font-weight: 700; line-height: 1.2; margin: 0;}
.pg-sub {opacity: .7; margin: .1rem 0 .2rem 0; font-size: .95rem;}
[data-testid="stHeading"] h3 {font-size: 1.15rem; padding: .2rem 0;}

/* numbers on top of a screen */
[data-testid="stMetric"] {border: 1px solid rgba(128,140,152,.28); border-radius: .7rem; padding: .7rem .9rem;}
[data-testid="stMetricValue"] {font-size: 1.45rem; font-variant-numeric: tabular-nums;}

/* tables inside chat bubbles and reports scroll instead of breaking the column */
[data-testid="stMarkdownContainer"] table {display: block; overflow-x: auto; font-size: .82rem;
  font-variant-numeric: tabular-nums;}
[data-testid="stMarkdownContainer"] td:first-child {white-space: nowrap;}

/* agent pipeline */
.pipe {display: flex; flex-direction: column; gap: .55rem; margin: .1rem 0 .4rem 0;}
.pipe-row {display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: .55rem;}
@media (max-width: 1100px) {.pipe-row {grid-template-columns: repeat(3, minmax(0, 1fr));}}
@media (max-width: 640px) {.pipe-row {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.ag {border: 1px solid rgba(128,140,152,.3); border-left: 4px solid rgba(128,140,152,.55); border-radius: .6rem;
  padding: .55rem .7rem; min-width: 0;}
.ag-head {display: flex; flex-direction: column; align-items: flex-start; gap: .25rem;}
.ag.main .ag-head {flex-direction: row; align-items: baseline; gap: .7rem; flex-wrap: wrap;}
.ag.main .ag-meta {margin: 0;}
.ag-name {font-weight: 600; font-size: .9rem; line-height: 1.25;}
.ag-no {opacity: .55; margin-right: .3rem; font-weight: 600;}
.ag-st {font-size: .74rem; font-weight: 600; padding: .05rem .45rem; border-radius: 1rem;
  background: rgba(128,140,152,.16); white-space: nowrap;}
.ag-meta {opacity: .68; font-size: .76rem; margin-top: .3rem; font-variant-numeric: tabular-nums;}
.ag.run {border-left-color: #2f7ed8; background: rgba(47,126,216,.09);}
.ag.run .ag-st {background: #2f7ed8; color: #fff;}
.ag.ask {border-left-color: #d08a00; background: rgba(208,138,0,.10);}
.ag.ask .ag-st {background: #a86f00; color: #fff;}
.ag.ok {border-left-color: #1d8a5f;}
.ag.ok .ag-st {background: rgba(29,138,95,.18);}
.ag.bad {border-left-color: #c93a3a; background: rgba(201,58,58,.09);}
.ag.bad .ag-st {background: #c93a3a; color: #fff;}
.ag.off {border-style: dashed; opacity: .6;}
@media (prefers-reduced-motion: no-preference) {
  .ag.run {animation: agpulse 1.6s ease-in-out infinite;}
  @keyframes agpulse {50% {box-shadow: 0 0 0 4px rgba(47,126,216,.16);}}
}

/* one message between the main agent and a task agent */
.msg {display: flex; gap: .5rem; align-items: baseline; flex-wrap: wrap; font-size: .85rem; margin: .1rem 0;}
.msg b {font-weight: 600;}
.msg .tm {opacity: .6; font-variant-numeric: tabular-nums; font-size: .78rem;}
.msg .tag {font-size: .72rem; font-weight: 600; padding: .05rem .45rem; border-radius: 1rem;}
.msg .tag.start {background: rgba(47,126,216,.16);}
.msg .tag.ok {background: rgba(29,138,95,.18);}
.msg .tag.failed {background: #c93a3a; color: #fff;}
</style>
"""


def apply() -> None:
    st.html(CSS)


def page_title(title: str, subtitle: str) -> None:
    st.html(f'<p class="pg-title">{escape(title)}</p><p class="pg-sub">{escape(subtitle)}</p>')


def seconds_so_far(s: dict) -> float:
    """Time of an agent, including the run that is still going on."""
    return s["seconds"] + (time.time() - s["_started"] if "_started" in s else 0.0)


def _card(name: str, number: str, s: dict, note: str = "") -> str:
    css, word = STATUS.get(s["status"], ("idle", s["status"]))
    meta = f"{seconds_so_far(s):.1f} s · {s['llm_calls']} LLM call{'' if s['llm_calls'] == 1 else 's'}"
    if s["runs"] > 1:
        meta += f" · {s['runs']} runs"
    if not s["runs"] and not s["llm_calls"]:
        meta = note
    number = f'<span class="ag-no">{number}</span>' if number else ""
    head = (f'<span class="ag-name">{number}{escape(AGENT_TITLES.get(name, name))}</span>'
            f'<span class="ag-st">{escape(word)}</span>')
    meta = f'<div class="ag-meta">{escape(meta)}</div>'
    if name == "main_agent":                                   # wide card: everything on one line
        return f'<div class="ag main {css}"><div class="ag-head">{head}{meta}</div></div>'
    return f'<div class="ag {css}"><div class="ag-head">{head}</div>{meta}</div>'


def pipeline(status: dict, order: list[str], notes: dict[str, str]) -> None:
    """The main agent and the six task agents, with the status of each of them."""
    cards = "".join(_card(a, str(i), status[a], notes.get(a, "")) for i, a in enumerate(order, 1))
    main = _card("main_agent", "", status["main_agent"], "plans, asks, starts one task agent at a time, reads its report")
    st.html(f'<div class="pipe">{main}<div class="pipe-row">{cards}</div></div>')


def message_head(when: str, sender: str, receiver: str, tag: str, css: str) -> None:
    name = lambda a: escape(AGENT_TITLES.get(a, a))  # noqa: E731
    st.html(f'<div class="msg"><span class="tm">{when}</span><b>{name(sender)} → {name(receiver)}</b>'
            f'<span class="tag {css}">{escape(tag)}</span></div>')
