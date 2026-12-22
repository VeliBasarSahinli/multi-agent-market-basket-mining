"""The six task agents: their tools, their instructions and a factory that creates a
fresh smolagents agent for every start.

Each tool is a thin wrapper around a plain function in tools/ . The wrapper
  * logs the tool call for the Agent Monitor,
  * stores the full result: the numbers of the report are written from it (agents/task_reports.py), not by the LLM,
  * returns only a compact JSON summary to the LLM (the dataset itself is never sent).
"""
from __future__ import annotations

import json
import re
import time

from smolagents import ToolCallingAgent, tool

from core import workspace
from core.config import DEFAULTS, TASK_AGENT_MAX_STEPS, TASK_MODEL
from core.llm import LoggedModel
from tools import evaluation, features, filtering, mining, outliers, transformation

from .context import current
from .plan_check import NotApproved, check_parameters
from .prompts import TASK_AGENT_COMMON, TASK_AGENT_INSTRUCTIONS, templates
from .task_reports import tool_was_used


def _run(agent: str, tool_name: str, func, approved: tuple[str, ...] = (), **kwargs) -> str:
    """approved: the arguments that must have the values the user approved (agents/plan_check.py)."""
    ctx = current()
    ctx.events.emit("tool_call", agent, f"{tool_name}({', '.join(f'{k}={v!r}' for k, v in kwargs.items())})")
    start = time.perf_counter()
    try:
        check_parameters({k: kwargs[k] for k in approved})
        result = func(**kwargs)
    except Exception as e:
        seconds = time.perf_counter() - start
        ctx.events.add_tool_seconds(agent, seconds)
        ctx.tool_results.setdefault(agent, []).append({"tool": tool_name, "ok": False, "error": str(e)})
        if not isinstance(e, NotApproved):           # that message repeats a value the LLM made up
            ctx.tool_errors.append(str(e))
        ctx.events.emit("error", agent, f"{tool_name} failed: {e}")
        raise
    seconds = time.perf_counter() - start
    ctx.events.add_tool_seconds(agent, seconds)
    record = {"tool": tool_name, "ok": True, "seconds": round(seconds, 3), "arguments": kwargs, "result": result}
    ctx.tool_results.setdefault(agent, []).append(record)
    ctx.tool_history.append(record)
    return json.dumps(result, default=str)


def _refuse(agent: str, tool_name: str, error: Exception) -> None:
    """The tool is not run. The reason is kept for the agent's report."""
    current().tool_results.setdefault(agent, []).append({"tool": tool_name, "ok": False, "error": str(error)})
    current().events.emit("error", agent, f"{tool_name} refused: {error}")
    raise error


def _or(value, key: str):
    """The LLM sometimes sends null for an optional argument: use the default from core/config.py instead."""
    return DEFAULTS[key] if value is None else value


D = DEFAULTS   # short name for the signatures below


# ------------------------------------------------------------------ Agent 1 tools
@tool
def load_and_transform(raw_path: str = "") -> str:
    """Load the raw Online Retail Excel file and write a clean, uniform table to the workspace
    (01_transformed.parquet): column names, types, text formats, missing values, derived features.

    Args:
        raw_path: path of the raw .xlsx file; leave empty for the default data/raw/online_retail.xlsx
    """
    return _run("data_transformation", "load_and_transform", transformation.transform_data,
                raw_path=raw_path or None)


@tool
def preview_table(file_name: str, n_rows: int = 3) -> str:
    """Show column types and a few sample rows (max 10) of a workspace table, e.g. 01_transformed.parquet.

    Args:
        file_name: workspace file name, e.g. 01_transformed.parquet
        n_rows: number of sample rows (1-10)
    """
    return _run(current().running_agent or "data_transformation", "preview_table", transformation.preview,
                file_name=file_name, n_rows=n_rows)


# ------------------------------------------------------------------ Agent 2 tools
@tool
def filter_records(country: str = "", sample_fraction: float = D["sample_fraction"],
                   test_fraction: float = D["test_fraction"], seed: int = D["seed"]) -> str:
    """Remove invalid (cancelled, quantity/price <= 0), duplicate and irrelevant (non-product) rows, optionally
    keep one country or a random sample of invoices, and split the invoices into training and hold-out test parts.

    Args:
        country: keep only this country (e.g. United Kingdom); empty = all countries
        sample_fraction: fraction of invoices to keep (1.0 = all; 0.1 or 0.5 for scalability runs)
        test_fraction: fraction of invoices set aside as hold-out test data
        seed: random seed for sampling and splitting
    """
    return _run("data_filtering", "filter_records", filtering.filter_data,
                approved=("country", "sample_fraction", "test_fraction", "seed"), country=country or None,
                sample_fraction=_or(sample_fraction, "sample_fraction"),
                test_fraction=_or(test_fraction, "test_fraction"), seed=_or(seed, "seed"))


# ------------------------------------------------------------------ Agent 3 tools
@tool
def build_baskets(min_basket_size: int = D["min_basket_size"]) -> str:
    """Build the market-basket transactions: one basket per invoice containing its distinct product stock codes,
    for the training and the hold-out invoices, plus an item catalogue (03_baskets.json, 03_items.csv).

    Args:
        min_basket_size: drop baskets with fewer distinct items than this (1 = keep every basket)
    """
    return _run("feature_extraction", "build_baskets", features.build_baskets, approved=("min_basket_size",),
                min_basket_size=_or(min_basket_size, "min_basket_size"))


# ------------------------------------------------------------------ Agent 4 tools
@tool
def detect_outliers(method: str = D["outlier_method"], k: float = D["outlier_k"]) -> str:
    """Detect abnormally large baskets (wholesale orders) by basket size. Does NOT change the data.

    Args:
        method: "iqr" (size > Q3 + k*IQR) or "zscore_log" (log size > mean + k*std)
        k: threshold multiplier (3.0 = far out)
    """
    current().approvals.pop("outlier_removal", None)   # a new detection needs a new approval of the user
    return _run("outlier_detection", "detect_outliers", outliers.detect_outliers, approved=("method", "k"),
                method=method or DEFAULTS["outlier_method"], k=_or(k, "outlier_k"))


def _new_request_since_approval() -> bool:
    """Did the user send a new request after approving the removal (e.g. "... and keep the outliers this time")?"""
    kinds = [(e.kind, e.data.get("approval_key")) for e in current().events.events]
    return ("chat_user", None) in kinds[max((i for i, k in enumerate(kinds) if k == ("answer", "outlier_removal")),
                                            default=0):]


@tool
def apply_outlier_decision(remove: bool) -> str:
    """Apply the user's decision about the detected outliers: remove=true deletes the outlier baskets
    (only allowed after the user approved it), remove=false keeps the data unchanged.

    Args:
        remove: true to remove the detected outlier baskets, false to keep all baskets
    """
    if remove and not current().approvals.get("outlier_removal"):
        _refuse("outlier_detection", "apply_outlier_decision", PermissionError(
            "the user has not approved outlier removal; the main agent must ask the user "
            "(approval_key='outlier_removal') first"))
    if not remove and current().approvals.get("outlier_removal") and not _new_request_since_approval():
        _refuse("outlier_detection", "apply_outlier_decision", ValueError(
            "the user approved the removal of the outliers: call the tool with remove=true"))
    return _run("outlier_detection", "apply_outlier_decision", outliers.apply_outlier_decision, remove=remove)


# ------------------------------------------------------------------ Agent 5 tools
@tool
def run_algorithms(min_support: float = D["min_support"], min_confidence: float = D["min_confidence"],
                   max_len: int = D["max_len"] or 0, algorithms: str = ",".join(D["algorithms"]),
                   repeats: int = D["repeats"]) -> str:
    """Run the frequent itemset algorithms on the same baskets with identical parameters, measure runtime and
    peak memory, and generate association rules.

    Args:
        min_support: minimum support as a fraction of the training baskets (0.01 = 1 %)
        min_confidence: minimum confidence of the rules
        max_len: maximum itemset length (0 = no limit)
        algorithms: comma-separated list from apriori, eclat, fpgrowth
        repeats: how many times each algorithm is timed (median is reported)
    """
    algos = [a.strip().lower().replace("-", "") for a in (algorithms or ",".join(DEFAULTS["algorithms"])).split(",")
             if a.strip()]
    return _run("algorithm_execution", "run_algorithms", mining.run_algorithms,
                approved=("min_support", "min_confidence", "max_len", "repeats"),
                min_support=_or(min_support, "min_support"), min_confidence=_or(min_confidence, "min_confidence"),
                max_len=_or(max_len, "max_len") or None,   # null -> default, 0 -> no limit
                algorithms=algos, repeats=_or(repeats, "repeats"))


# ------------------------------------------------------------------ Agent 6 tools
@tool
def evaluate_results(top_k: int = D["top_k"]) -> str:
    """Evaluate and compare the results of the algorithms: itemsets, rules, support/confidence/lift, agreement,
    hold-out rule quality and recommendation hit rate, runtime and memory.

    Args:
        top_k: number of top rules (by lift) to include per algorithm
    """
    return _run("evaluation", "evaluate_results", evaluation.evaluate_results, top_k=_or(top_k, "top_k"))


# ------------------------------------------------------------------ agent definitions
TASK_AGENTS = {
    #  name                   title (for the prompt)     tools                                       "main" tools
    "data_transformation": ("Data Transformation", [load_and_transform, preview_table], {"load_and_transform"}),
    "data_filtering":      ("Data Filtering", [filter_records], {"filter_records"}),
    "feature_extraction":  ("Feature Extraction", [build_baskets], {"build_baskets"}),
    "outlier_detection":   ("Outlier Detection", [detect_outliers, apply_outlier_decision],
                            {"detect_outliers", "apply_outlier_decision"}),
    "algorithm_execution": ("Algorithm Execution", [run_algorithms], {"run_algorithms"}),
    "evaluation":          ("Evaluation", [evaluate_results], {"evaluate_results"}),
}


_PHASE = re.compile(r"\bphase\W{0,3}(detect|apply)\b", re.IGNORECASE)


def outlier_phase(instruction: str) -> str:
    """Which phase the main agent asked for: the FIRST "phase detect" / "phase: apply" / "phase=apply" in the
    instruction decides. A stray word "apply" is not enough ("Phase detect ... do not apply anything yet" is a
    detection), and without an explicit phase it is always "detect".
    "apply" also needs an earlier detection result; otherwise the agent detects first."""
    m = _PHASE.search(instruction)
    if m and m.group(1).lower() == "apply" and (workspace.root() / "04_outliers.json").exists():
        return "apply"
    return "detect"


def create_task_agent(name: str, instruction: str = "") -> ToolCallingAgent:
    """A NEW agent object for every start: a task agent has no memory of earlier runs."""
    title, tools, _ = TASK_AGENTS[name]
    if name == "outlier_detection":
        # detect phase: may only detect; apply phase: may only apply the user's decision
        tools = [detect_outliers] if outlier_phase(instruction) == "detect" else [apply_outlier_decision]
    system = TASK_AGENT_COMMON.format(title=title, instructions=TASK_AGENT_INSTRUCTIONS[name])
    return ToolCallingAgent(
        tools=tools,
        model=LoggedModel(TASK_MODEL, name, current().events),
        prompt_templates=templates(system),
        max_steps=TASK_AGENT_MAX_STEPS,
        verbosity_level=0,
        name=name,
        final_answer_checks=[tool_was_used],
    )
