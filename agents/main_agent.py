"""The main agent (orchestrator).

It is a smolagents ToolCallingAgent whose only tools are
  * start_task_agent(agent_name, instruction): creates a NEW task agent, runs it, waits for its report
  * ask_user(question, approval_key): asks the user (plan approval, outlier removal, ...)
so it can never touch data itself, and a task agent can never start another task agent.

Rules that must not depend on the LLM are enforced in code:
  * no task agent starts before the user approved a plan            (approval "plan")
  * outliers are not removed before the user approved it            (approval "outlier_removal")
  * the numbers in that question come from the tool, and "yes" always means "remove"  (agents/outlier_question.py)
  * only one task agent runs at a time
  * the status ok/failed of a report comes from the tools, not from the LLM
  * the tools run with the parameters the user approved                       (agents/plan_check.py)
  * the main agent cannot finish before every agent of the workflow has run   (agents/workflow_check.py)
  * the numbers in the task agents' reports are written from the tool results (agents/task_reports.py)
  * the results in the final answer are written from the tool results         (agents/final_results.py)
  * "X was the fastest / slowest / leanest" in the LLM's words must match them  (agents/claim_check.py)
  * every other number in an answer comes from a tool result                  (agents/number_check.py)
"""
from __future__ import annotations

import json
import re
import threading

from smolagents import ToolCallingAgent, tool
from smolagents.memory import ActionStep

from core import workspace
from core.config import DISABLED_AGENTS, MAIN_AGENT_MAX_STEPS, MAIN_MODEL, TASK_AGENT_ORDER
from core.events import EventLog
from core.llm import LoggedModel, is_rate_limit, rate_limit_advice

from .context import RunContext, current, set_current
from .final_results import (final_answer, numbers_are_checked, own_words, request_results, results_block,
                            results_line)
from .outlier_question import outlier_question
from .prompts import DEFAULTS_LINE, MAIN_AGENT_INSTRUCTIONS, templates
from .task_agents import TASK_AGENTS, create_task_agent
from .task_reports import report_block
from .user_channel import UserChannel
from .workflow_check import missing_agents, workflow_is_finished

_one_agent_at_a_time = threading.Lock()

# workspace file each agent needs (written by the previous agent)
PREREQUISITES = {
    "data_filtering": ("01_transformed.parquet", "data_transformation"),
    "feature_extraction": ("02_train.parquet", "data_filtering"),
    "outlier_detection": ("03_baskets.json", "feature_extraction"),
    "algorithm_execution": ("03_baskets.json", "feature_extraction"),
    "evaluation": ("05_mining/summary.json", "algorithm_execution"),
}


@tool
def start_task_agent(agent_name: str, instruction: str) -> str:
    """Start ONE task agent with an instruction and wait for its report (status, the results of its tool,
    and its own short comment).

    Args:
        agent_name: one of data_transformation, data_filtering, feature_extraction, outlier_detection, algorithm_execution, evaluation
        instruction: short concrete task for the agent, including all parameters it needs (e.g. "min_support=0.01, min_confidence=0.3")
    """
    ctx = current()
    if agent_name not in TASK_AGENTS:
        return json.dumps({"status": "failed", "error": f"unknown agent; valid: {TASK_AGENT_ORDER}"})
    if agent_name in DISABLED_AGENTS:
        ctx.events.emit("info", agent_name, "agent is switched off in the configuration: skipped")
        ctx.events.set_status(agent_name, "skipped")
        return json.dumps({"agent": agent_name, "status": "skipped", "reason": "switched off in the configuration"})
    if not ctx.approvals.get("plan"):
        return json.dumps({"status": "failed", "error": "the user has not approved a plan yet: call ask_user "
                                                         "with your plan and approval_key='plan' first"})
    if agent_name in PREREQUISITES:
        needed, producer = PREREQUISITES[agent_name]
        if not (workspace.root() / needed).exists():
            return json.dumps({"agent": agent_name, "status": "failed", "error": f"{needed} is missing: "
                               f"start {producer} first (follow the workflow order)"})
    if not _one_agent_at_a_time.acquire(blocking=False):
        return json.dumps({"status": "failed", "error": "another task agent is still running: start one at a time"})
    try:
        return _run_task_agent(ctx, agent_name, instruction)
    finally:
        _one_agent_at_a_time.release()


def _run_task_agent(ctx: RunContext, agent_name: str, instruction: str) -> str:
    ctx.events.emit("agent_start", agent_name, instruction)
    ctx.events.set_status(agent_name, "running")
    ctx.running_agent = agent_name
    ctx.started.append(agent_name)
    ctx.tool_results[agent_name] = []
    agent = create_task_agent(agent_name, instruction)
    comment = None
    try:
        written = str(agent.run(instruction))
    except Exception as e:  # noqa: BLE001 - the technical error goes to the log; the status comes from the tools
        ctx.events.emit("error", agent_name, f"agent stopped: {e}")
        written = ""
        comment = ("(no comment: the rate limit of the language model was reached)" if is_rate_limit(e)
                   else "(no comment: the language model gave no usable answer)")
    finally:
        ctx.running_agent = None

    main_tools = TASK_AGENTS[agent_name][2]
    results = ctx.tool_results[agent_name]
    done = [r for r in results if r["ok"] and r["tool"] in main_tools]
    report = {"agent": agent_name, "status": "ok" if done else "failed"}
    if done:
        report["results_from_tools"] = report_block(done[-1]["tool"], done[-1]["result"])
    else:
        report["errors"] = [r["error"] for r in results if not r["ok"]][-2:] or ["the agent did not run its tool"]
    compared = [done[-1]["result"]] if done and done[-1]["tool"] in ("run_algorithms", "evaluate_results") else []
    report["comment_of_the_agent"] = (comment or own_words(written, compared))[:600]
    # the Agent Monitor shows the same text as the main agent gets
    shown = [report["comment_of_the_agent"], report.get("results_from_tools", "")]
    shown += [f"Error: {e}" for e in report.get("errors", [])]
    ctx.events.emit("agent_report", agent_name, "\n\n".join(filter(None, shown)), status=report["status"],
                    written_by_llm=written,
                    tool_results=[{"tool": r["tool"], "result": r.get("result"), "error": r.get("error")} for r in results])
    ctx.events.set_status(agent_name, "done" if done else "failed")
    return json.dumps(report, default=str, ensure_ascii=False)


@tool
def ask_user(question: str, approval_key: str = "") -> str:
    """Ask the user a question and wait for the answer. Use approval_key="plan" to get your plan approved before
    starting task agents, and approval_key="outlier_removal" before outliers are removed.

    Args:
        question: the question with what the user needs to decide; for outlier_removal only "Shall I remove them?" (the numbers are added automatically)
        approval_key: "plan", "outlier_removal", or empty for a normal question
    """
    ctx = current()
    log = {}
    if approval_key == "outlier_removal":
        if not all((workspace.root() / f).exists() for f in ("03_baskets.json", "04_outliers.json")):
            return json.dumps({"error": "no outlier detection result yet: start outlier_detection with phase detect "
                                        "first, then ask the user"})
        log["written_by_llm"] = question
        question = outlier_question(question)
    ctx.events.emit("question", "main_agent", question, approval_key=approval_key, **log)
    ctx.events.set_status("main_agent", "waiting for user")
    answer, approved = ctx.channel.ask(question, approval_key)
    ctx.events.set_status("main_agent", "running")
    ctx.events.emit("answer", "user", answer, approved=approved, approval_key=approval_key)
    reply = {"user_answer": answer}
    if approval_key:
        ctx.approvals[approval_key] = approved is True       # an unclear answer approves nothing
        reply["approved"] = approved is True
        if approval_key == "plan" and approved is True:
            ctx.approved_plan = {"text": question, "at": len(ctx.events.events) - 1}     # at = the answer event
        if approved is None:
            reply["unclear"] = True
            reply["note"] = ("not a clear yes or no, so nothing was approved. Ask the user again with a short "
                             "yes/no question that takes their words into account (adapt the plan if they asked "
                             "for a change).")
    return json.dumps(reply)


def _shorten_old_observations(step, agent=None, **_):
    """Keep the main agent's prompt small: older reports are shortened (the full ones are in the log)."""
    if not isinstance(step, ActionStep) or agent is None:
        return
    steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    for old in steps[:-3]:
        if old.observations and len(old.observations) > 400:
            old.observations = old.observations[:400] + " ...(shortened)"


def _clean(answer: str) -> str:
    """gpt-oss sometimes leaks a planning sentence ("We now provide final answer.") before the answer."""
    return re.sub(r"^\s*(We|I)\s+(now\s+|will\s+|should\s+)?(provide|give|output|write)[^.\n]*\.\s*", "",
                  answer, flags=re.IGNORECASE)


def _session_context(ctx: RunContext) -> str:
    """What happened earlier in the session, in a few lines written by code. The main agent gets this instead of all
    steps of the earlier requests, which would fill the token-per-minute limit of a free LLM tier."""
    lines = ["Earlier in this session (done already, for your information):"]
    for e in ctx.earlier[-4:]:
        lines.append(f"- The user asked: {e['request'][:300]}")
        lines.append(f"  Task agents run: {', '.join(e['agents']) or 'none'}. Your answer began: "
                     + " ".join(e["answer"].split())[:250])
    for e in [e for e in ctx.earlier if e["results"]][-2:]:
        lines += [f"Results of \"{e['request'][:60]}\": {results_line(r)}"[:900] for r in e["results"][-2:]]
    if ctx.approved_plan:
        lines.append(f"Last plan approved by the user: {ctx.approved_plan['text'][:700]}")
    missing = missing_agents()
    have = [a for a in TASK_AGENT_ORDER if a not in missing and a not in DISABLED_AGENTS]
    lines.append(f"Outputs in the workspace: {', '.join(have) or 'none'}. Missing: {', '.join(missing) or 'none'}.")
    return "\n".join(lines)


class Orchestrator:
    """One user session: for every request the main agent gets a short summary of the earlier ones."""

    def __init__(self, events: EventLog, channel: UserChannel, verbose: bool = False):
        self.ctx = RunContext(events=events, channel=channel)
        set_current(self.ctx)
        disabled = (f"Switched off in the configuration (skip them): {', '.join(sorted(DISABLED_AGENTS))}\n"
                    if DISABLED_AGENTS else "")
        self.agent = ToolCallingAgent(
            tools=[start_task_agent, ask_user],
            model=LoggedModel(MAIN_MODEL, "main_agent", events),
            prompt_templates=templates(MAIN_AGENT_INSTRUCTIONS.format(disabled=disabled, defaults=DEFAULTS_LINE)),
            max_steps=MAIN_AGENT_MAX_STEPS,
            max_tool_threads=1,
            verbosity_level=1 if verbose else 0,
            name="main_agent",
            step_callbacks=[_shorten_old_observations],
            final_answer_checks=[workflow_is_finished, numbers_are_checked],
        )

    def handle(self, user_message: str) -> str:
        ctx = self.ctx
        set_current(ctx)
        events = ctx.events
        task = user_message if not ctx.earlier else f"{_session_context(ctx)}\n\nRequest of the user now: {user_message}"
        events.emit("chat_user", "user", user_message)
        events.set_status("main_agent", "running")
        # the main agent object lives for the whole session: its checks start fresh for every request
        ctx.started, ctx.finish_rejected, ctx.history_at, ctx.tool_errors = [], -1, len(ctx.tool_history), []
        self.agent._number_check_failed = False
        self.agent._unverified_numbers = None
        log = {}
        try:
            answer = _clean(str(self.agent.run(task, reset=True)))
            stopped = False
        except Exception as e:  # noqa: BLE001 - the technical error goes to the log, the user gets a plain sentence
            events.emit("error", "main_agent", f"main agent stopped: {e}")
            reason = ("the rate limit of the language model was reached" + rate_limit_advice(e) if is_rate_limit(e)
                      else "the language model did not give a usable answer")
            done = f"Finished for this request: {', '.join(ctx.started)}." if ctx.started else "No task agent was started."
            answer = f"I stopped here because {reason}. {done} You can repeat or continue your request."
            stopped = True
        results = request_results()
        if stopped:
            answer = "\n\n".join([answer] + [results_block(r) for r in results])
        elif results:
            log["written_by_llm"] = answer
            answer = final_answer(answer, results)
        ctx.earlier.append({"request": user_message, "agents": list(ctx.started), "answer": answer, "results": results})
        if self.agent._unverified_numbers:
            answer += (f"\n\n⚠ Not verified: {', '.join(self.agent._unverified_numbers)} "
                       "do not appear in any tool result.")
        missing = missing_agents() if ctx.started else []
        if missing:
            answer += (f"\n\nℹ Not run yet: {', '.join(missing)}. The Results & Analysis screen is complete only after "
                       "these agents have run.")
        events.set_status("main_agent", "done")
        events.emit("chat_main", "main_agent", answer, **log)
        return answer
