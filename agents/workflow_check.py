"""Code-enforced rule "the main agent does not finish before the workflow is finished".

Every tool deletes the outputs of the later stages (core/workspace.invalidate_after), so after any task agent
ran, a missing output means: that agent still has to run. Used as a smolagents `final_answer_check`:
  * a premature final answer is rejected and the main agent is told which agent comes next;
  * if it insists without having started another agent (the user asked for a partial run, or an agent failed
    twice), the answer is accepted, but Orchestrator.handle adds which agents did not run: nothing is skipped silently.
"""
from __future__ import annotations

import re

from core import workspace
from core.config import DISABLED_AGENTS, TASK_AGENT_ORDER

from .context import current

STAGE_OUTPUT = {
    "data_transformation": "01_transformed.parquet",
    "data_filtering": "02_train.parquet",
    "feature_extraction": "03_baskets.json",
    "outlier_detection": "04_baskets_clean.json",       # written by phase "apply", also when the outliers are kept
    "algorithm_execution": "05_mining/summary.json",
    "evaluation": "06_evaluation.json",
}
_STOP = re.compile(r"\b(stop|cancel|abort|dur|durdur|iptal|vazgeç\w*)\b", re.IGNORECASE)


def missing_agents() -> list[str]:
    """Enabled task agents whose output is not in the workspace (in workflow order)."""
    return [a for a in TASK_AGENT_ORDER
            if a not in DISABLED_AGENTS and not (workspace.root() / STAGE_OUTPUT[a]).exists()]


def _user_said_stop(ctx) -> bool:
    events = ctx.events.events
    request_at = max((i for i, e in enumerate(events) if e.kind == "chat_user"), default=0)
    return any(e.kind == "answer" and _STOP.search(e.text) for e in events[request_at:])


def workflow_is_finished(final_answer, memory, agent=None) -> bool:
    ctx = current()
    missing = missing_agents() if ctx.started else []
    if not missing or ctx.finish_rejected == len(ctx.started) or _user_said_stop(ctx):
        return True
    ctx.finish_rejected = len(ctx.started)
    ctx.events.emit("info", "main_agent", f"workflow check: {missing} did not run yet, final answer rejected")
    if missing[0] == "outlier_detection" and (workspace.root() / "04_outliers.json").exists():
        step = ("outlier_detection has only detected so far: if the user did not decide yet, ask with ask_user "
                "(approval_key='outlier_removal'); then start it with 'Phase apply:'")
    else:
        step = f"start {missing[0]}"
    raise ValueError(f"the workflow is not finished, these agents did not run yet: {missing}. Next step: {step}. "
                     "Only if the user asked for a partial run or an agent failed twice, call final_answer again.")
