"""Code-enforced rule "the numbers in the reports come from the tools, not from the LLM", for the
reports of the task agents. Used by main_agent._run_task_agent.

Live tests of 1 and 2 December 2026: the numbers of the LLM's reports were real, but some had the wrong label ("1,454
descriptions imputed (1,344 filled, 110 remain)", "131,125 unique descriptions" for 131,125 changed records, "57 baskets
(2.59%)" where 2.59 % belongs to 41). So a report has two parts:
  1. report_block() : what the agent has to report, written here from the result of its tool
  2. the comment    : the LLM's own words, without every sentence that has a number in it (final_results.own_words)
The Agent Monitor shows exactly this text, and the main agent gets it as well.

To add a field to a report: return it in the tool function (tools/<agent>.py) and add a line here.
"""
from __future__ import annotations

import re

from .context import current
from .final_results import _same_for_all, results_block


def _lines(title: str, *lines: str) -> str:
    return "\n".join([f"**{title} (from the tools)**", ""] + [f"- {line}" for line in lines])


def _plain(text: str) -> str:
    """Text from the data as it is: no Markdown (a product is called "*BOOMBOX IPOD CLASSIC")."""
    return re.sub(r"([*`$~|])", r"\\\1", str(text))


def _parts(total: int, train: int, test: int) -> str:
    return f"{total:,} in total = {train:,} training + {test:,} hold-out test"


# ------------------------------------------------------------------ one function per tool
def _transformation(r: dict) -> str:
    missing = ", ".join(f"{n:,} in {column}" for column, n in r["missing_values_before"].items()) or "none"
    return _lines(
        "Data Transformation",
        f"Records: {r['before']['records']:,} before, {r['after']['records']:,} after the transformation.",
        f"Features: {r['before']['features']} before, {r['after']['features']} after "
        f"(new: {', '.join(r['new_features'])}).",
        f"Missing values before: {missing}.",
        f"Missing descriptions: {r['missing_description_filled_from_same_stock_code']:,} filled with the most common "
        f"description of the same stock code, {r['missing_description_left']:,} still missing.",
        f"Missing customer ids: {r['missing_customer_id_marked_unknown']:,} marked as UNKNOWN.",
        f"Descriptions changed to a uniform format (upper case, single spaces): {r['descriptions_normalised']:,} records.",
        f"Invoice dates: {r['date_range'][0]} to {r['date_range'][1]}.",
        f"Output: {r['output_file']}")


def _filtering(r: dict) -> str:
    p = r["parameters"]
    removed = "; ".join(f"{x['rule']}: {x['rows_removed']:,}" for x in r["removed_by_rule"])
    return _lines(
        "Data Filtering",
        f"Rows: {r['rows_before']:,} before, {r['rows_after']:,} after the filtering ({r['rows_removed_total']:,} removed).",
        f"Rows removed by each rule (in this order, each rule sees only the rows left by the rules before it): {removed}.",
        f"Invoices left: {_parts(r['invoices_total'], r['invoices_train'], r['invoices_test_holdout'])}.",
        f"Distinct products left: {r['distinct_products']:,}. Countries left: {r['countries']}.",
        f"Parameters: country {p['country'] or 'all'}, sample_fraction {p['sample_fraction']:g}, "
        f"test_fraction {p['test_fraction']:g}, seed {p['seed']}.",
        f"Output: {', '.join(r['output_files'])}")


def _baskets(r: dict) -> str:
    s = r["basket_size"]
    top = "; ".join(f"{_plain(x['item'])} in {x['baskets']:,} baskets ({x['support']:.2%})" for x in r["top_items"])
    return _lines(
        "Feature Extraction",
        f"Type: {r['representation']}.",
        f"Baskets: {_parts(r['baskets_total'], r['baskets_train'], r['baskets_test_holdout'])}.",
        f"Minimum basket size {r['min_basket_size']}: {r['baskets_dropped_too_small']:,} smaller baskets dropped "
        "(training and hold-out).",
        f"Distinct items in the training baskets: {r['distinct_items_train']:,}.",
        f"Items per training basket: mean {s['mean']:g}, median {s['median']:g}, 95th percentile {s['p95']:g}, "
        f"largest {s['max']:,}. Training baskets with a single item: {s['single_item_baskets']:,}.",
        f"Most frequent items (training baskets): {top}.",
        f"Output: {', '.join(r['output_files'])}")


def _detection(r: dict) -> str:
    return _lines("Outlier Detection", r["summary_text"], f"Rule: {r['rule'].replace('*', ' × ')}.",
                  "Nothing was removed: the user decides about these baskets.")


def _decision(r: dict) -> str:
    return _lines(
        "Outlier Detection",
        f"Decision about the outliers: {r['decision']}.",
        f"Baskets removed: {_parts(r['removed_total'], r['removed_train'], r['removed_test'])}.",
        f"Baskets left: {r['baskets_train_after']:,} training, {r['baskets_test_after']:,} hold-out test.",
        f"Output: {r['output_file']}")


def _mining(r: dict) -> str:
    lengths = _same_for_all({a: ", ".join(f"{n:,} of length {k}" for k, n in v["itemsets_by_length"].items()) or "none"
                             for a, v in r["algorithms"].items()})
    lines = [f"- Frequent = in at least {r['min_count']:,} training baskets. Input: {r['input_file']} "
             f"({r['distinct_items']:,} distinct items)."]
    lines += [f"- Itemsets by length ({who}): {text}." for who, text in lengths]
    return "\n".join([results_block(r)] + lines)


BLOCKS = {
    "load_and_transform": _transformation,
    "filter_records": _filtering,
    "build_baskets": _baskets,
    "detect_outliers": _detection,
    "apply_outlier_decision": _decision,
    "run_algorithms": _mining,
    "evaluate_results": results_block,
}


def report_block(tool_name: str, result: dict) -> str:
    return BLOCKS[tool_name](result)


# ------------------------------------------------------------------ final_answer_check of the task agents
def tool_was_used(final_answer, memory, agent=None) -> bool:
    """A report without any tool call is rejected once ("Now I call the tool." is not a report)."""
    ctx = current()
    name = getattr(agent, "name", "") or ""
    if ctx.tool_results.get(name) or getattr(agent, "_no_tool_rejected", False):
        return True
    agent._no_tool_rejected = True
    ctx.events.emit("info", name, "report rejected: the agent has not called its tool yet")
    raise ValueError("you have not called your tool yet: call it first, then call final_answer")
