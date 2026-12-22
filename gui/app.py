"""GUI of the multi-agent association rule mining application.

    streamlit run gui/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Multi-Agent Association Rule Mining", page_icon="🧺", layout="wide")

from core import workspace  # noqa: E402
from gui import screen_dataset, screen_results, screen_workflow, style  # noqa: E402
from gui.session import get_session  # noqa: E402

SCREENS = {
    "1 · Dataset Manager": screen_dataset.render,
    "2 · Workflow Runner & Agent Monitor": screen_workflow.render,
    "3 · Results & Analysis": screen_results.render,
}

style.apply()
with st.sidebar:
    st.title("🧺 Basket Agents")
    st.caption("Apriori, Eclat and FP-Growth on UCI Online Retail, run by a main agent and six task agents.")
    screen = st.radio("Screen", list(SCREENS), index=1, label_visibility="collapsed")
    st.divider()
    with st.popover("🗑 Clear workspace", width="stretch"):
        st.write("Deletes every file the agents wrote (workspace/), so the next workflow starts from scratch. "
                 "The raw dataset, the logs and exports/ stay.")
        busy = get_session().busy
        if st.button("Yes, delete the workspace files", type="primary", disabled=busy):
            workspace.invalidate_after(0)
            st.cache_data.clear()
            st.rerun()
        if busy:
            st.caption("A workflow is running: wait until it finishes.")

SCREENS[screen]()
with st.sidebar:
    st.divider()
    st.caption("Own Apriori · Eclat · FP-Growth implementations  \nsmolagents · LiteLLM · Streamlit")
