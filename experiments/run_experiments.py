"""Performance analysis of the three algorithms and of the agent workflow.

Runs the same tool functions the task agents use, without the LLM, in a separate workspace
(exports/experiments/workspace), so the numbers are reproducible and the GUI's results stay untouched.

    python experiments/run_experiments.py            # full analysis (~5 min; keep the computer idle)
    python experiments/run_experiments.py --quick    # fewer repeats, for a smoke test
    python experiments/run_experiments.py --figures-only   # redraw figures from the saved CSVs + read the logs again

Outputs (exports/experiments/*.csv and exports/figures/*.png):
  stages.csv        tool time of every task agent for 10 %, 50 %, 100 % of the invoices
  size.csv          runtime / memory / itemsets of each algorithm for the three sizes
  minsup.csv        effect of the main parameter (minimum support)
  outliers.csv      results with and without the outlier detection step
  significance.csv  Friedman test + pairwise Wilcoxon tests (Holm-corrected) on the runtimes
  llm_usage.csv     LLM calls and time of the main agent and of each task agent (from logs/)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from core import workspace  # noqa: E402
from core.config import EXPORTS, LOGS, TASK_AGENT_ORDER  # noqa: E402
from gui.charts import (ALGO_ORDER, png_algo_bar, png_algo_lines, png_grouped_bars,  # noqa: E402
                        _mpl)
from tools import evaluation, features, filtering, mining, outliers, transformation  # noqa: E402

OUT = EXPORTS / "experiments"
FIG = EXPORTS / "figures"
SIZES = [0.1, 0.5, 1.0]
MINSUPS = [0.03, 0.02, 0.015, 0.01, 0.0075, 0.005]


def timed(func, **kwargs):
    start = time.perf_counter()
    result = func(**kwargs)
    return result, time.perf_counter() - start


def prepare(fraction: float, remove_outliers: bool) -> dict:
    """Agents 2-4 for one dataset size. Returns the tool time of each stage."""
    times = {}
    _, times["data_filtering"] = timed(filtering.filter_data, sample_fraction=fraction)
    _, times["feature_extraction"] = timed(features.build_baskets)
    _, t_detect = timed(outliers.detect_outliers)
    _, t_apply = timed(outliers.apply_outlier_decision, remove=remove_outliers)
    times["outlier_detection"] = t_detect + t_apply
    return times


def mine_and_evaluate(min_support: float, repeats: int) -> tuple[dict, dict, float, float]:
    summary, t_mine = timed(mining.run_algorithms, min_support=min_support, repeats=repeats)
    ev, t_eval = timed(evaluation.evaluate_results)
    return summary, ev, t_mine, t_eval


def rows_for(summary: dict, ev: dict, **extra) -> list[dict]:
    rows = []
    for a, r in summary["algorithms"].items():
        q = ev["algorithms"][a]
        rows.append({**extra, "algorithm": a, "transactions": summary["transactions"],
                     "runtime_s": r["runtime_seconds"], "runtime_std": float(np.std(r["runtimes_all"])),
                     "runtimes": json.dumps(r["runtimes_all"]), "memory_mb": r["peak_memory_mb"],
                     "itemsets": r["frequent_itemsets"], "rules": r["rules"],
                     "mean_confidence": q["rule_quality"]["mean_confidence"],
                     "median_lift": q["rule_quality"]["median_lift"],
                     "holdout_hit_rate_at_5": q["holdout"].get("hit_rate_at_5"),
                     "holdout_mean_confidence": q["holdout"].get("mean_test_confidence")})
    return rows


def significance(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Blocks = every (configuration, repetition); treatments = the three algorithms."""
    blocks = {a: [] for a in ALGO_ORDER}
    for df in frames:
        keys = [c for c in df.columns if c in ("min_support", "fraction")]
        for _, g in df.groupby(keys):
            runs = {r.algorithm: json.loads(r.runtimes) for r in g.itertuples()}
            n = min(len(v) for v in runs.values())
            for a in ALGO_ORDER:
                blocks[a].extend(runs[a][:n])
    rows = []
    stat, p = stats.friedmanchisquare(*[blocks[a] for a in ALGO_ORDER])
    rows.append({"test": "Friedman (3 algorithms)", "pair": "all", "n_blocks": len(blocks[ALGO_ORDER[0]]),
                 "statistic": round(float(stat), 3), "p_value": float(p), "p_holm": float(p)})
    pairs = []
    for a, b in combinations(ALGO_ORDER, 2):
        res = stats.wilcoxon(blocks[a], blocks[b])
        pairs.append({"test": "Wilcoxon signed-rank", "pair": f"{a} vs {b}", "n_blocks": len(blocks[a]),
                      "statistic": round(float(res.statistic), 3), "p_value": float(res.pvalue),
                      "median_diff_s": round(float(np.median(np.array(blocks[a]) - np.array(blocks[b]))), 4)})
    order = sorted(range(len(pairs)), key=lambda i: pairs[i]["p_value"])
    running = 0.0
    for rank, i in enumerate(order):                      # Holm step-down correction
        running = max(running, min(1.0, pairs[i]["p_value"] * (len(pairs) - rank)))
        pairs[i]["p_holm"] = running
    rows.extend(pairs)
    df = pd.DataFrame(rows)
    df["significant_0.05"] = df["p_holm"] < 0.05
    return df


def _complete_workflows(session: Path) -> list[tuple[list[dict], float, float]]:
    """(events, start, end) of every request of a session in which all six task agents reported "ok"."""
    events = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
    starts = [i for i, e in enumerate(events) if e["kind"] == "chat_user"]
    found = []
    for i, nxt in zip(starts, starts[1:] + [len(events)]):
        part = events[i:nxt]
        ok = {e["agent"] for e in part if e["kind"] == "agent_report" and e["data"].get("status") == "ok"}
        if ok >= set(TASK_AGENT_ORDER) and part[-1]["kind"] == "chat_main":
            found.append((part, part[0]["time"], part[-1]["time"]))
    return found


def _agent_seconds(part: list[dict], agent: str) -> float:
    """Task agent: from its start message to its report. Main agent: the whole workflow without the user's answers."""
    total, since = 0.0, None
    for e in part:
        begins = e["kind"] in ("chat_user", "answer") if agent == "main_agent" else \
            e["kind"] == "agent_start" and e["agent"] == agent
        ends = e["kind"] in ("question", "chat_main") if agent == "main_agent" else \
            e["kind"] == "agent_report" and e["agent"] == agent
        if begins:
            since = e["time"]
        elif ends and since is not None:
            total, since = total + e["time"] - since, None
    return total


def llm_usage(logs: Path) -> pd.DataFrame:
    """LLM calls and time of every agent, averaged over the complete workflows found in the session logs.

    Tokens are per call: for a malformed call that core/llm.py repaired, the provider reports an error without token
    counts, so a sum over all calls would be too small."""
    records, tokens, n = [], [], 0
    for session in sorted(p for p in Path(logs).glob("*/") if (p / "llm_calls.jsonl").exists()):
        calls = [json.loads(line) for line in (session / "llm_calls.jsonl").read_text().splitlines()]
        for part, start, end in _complete_workflows(session):
            n += 1
            for agent in ["main_agent", *TASK_AGENT_ORDER]:
                mine = [c for c in calls if c["agent"] == agent and start <= c["time"] <= end]
                done = [c for c in mine if not c.get("error")]
                records.append({
                    "agent": agent, "calls": len(done), "repaired_calls": sum(bool(c["answer"].get("note")) for c in done),
                    "rejected_calls": len(mine) - len(done), "llm_seconds": sum(c["seconds"] for c in mine),
                    "agent_seconds": _agent_seconds(part, agent),
                    "rate_limit_wait_s": sum(e["data"].get("seconds", 0.0) for e in part
                                             if e["kind"] == "rate_limit" and e["agent"] == agent)})
                tokens += [{"agent": agent, "input_tokens_per_call": c["input_tokens"],
                            "output_tokens_per_call": c["output_tokens"]} for c in done if c["input_tokens"]]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).groupby("agent", sort=False).mean().round(2)
    df = df.join(pd.DataFrame(tokens).groupby("agent").mean().round(0))
    df.insert(0, "workflows", n)
    return df.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved CSV files")
    ap.add_argument("--logs", type=Path, default=LOGS, help="folder with the session logs for the LLM usage")
    args = ap.parse_args()
    if args.figures_only:
        read = lambda n: pd.read_csv(OUT / f"{n}.csv")  # noqa: E731
        usage = llm_usage(args.logs)
        usage.to_csv(OUT / "llm_usage.csv", index=False)
        figures(read("stages"), read("size"), read("minsup"), read("outliers"), usage)
        print(f"figures redrawn in {FIG.relative_to(ROOT)}")
        return
    repeats = 2 if args.quick else args.repeats
    minsups = [0.02, 0.01] if args.quick else MINSUPS
    OUT.mkdir(parents=True, exist_ok=True)
    workspace.use(OUT / "workspace")

    print("Agent 1 (transformation) on the full raw file ...")
    _, t_transform = timed(transformation.transform_data)

    # --- dataset size: tool time of every agent + algorithm runtime / memory -----------------
    stage_rows, size_rows = [], []
    for fraction in SIZES:
        print(f"size {fraction:.0%} ...")
        times = prepare(fraction, remove_outliers=True)
        summary, ev, t_mine, t_eval = mine_and_evaluate(0.01, repeats)
        stage_rows.append({"fraction": fraction, "data_transformation": round(t_transform, 2),
                           **{k: round(v, 3) for k, v in times.items()},
                           "algorithm_execution": round(t_mine, 3), "evaluation": round(t_eval, 3),
                           "baskets": summary["transactions"]})
        size_rows += rows_for(summary, ev, fraction=fraction, min_support=0.01)
    stages = pd.DataFrame(stage_rows)
    size = pd.DataFrame(size_rows)

    # --- main parameter: minimum support (100 %, outliers removed) ------------------------------
    prepare(1.0, remove_outliers=True)
    minsup_rows = []
    for ms in minsups:
        print(f"min_support {ms} ...")
        summary, ev, _, _ = mine_and_evaluate(ms, repeats)
        minsup_rows += rows_for(summary, ev, min_support=ms)
    minsup = pd.DataFrame(minsup_rows)

    # --- with and without the outlier detection step ------------------------------------------
    out_rows = []
    for remove in (False, True):
        print(f"outliers removed={remove} ...")
        prepare(1.0, remove_outliers=remove)
        for ms in (0.02, 0.01):
            summary, ev, _, _ = mine_and_evaluate(ms, repeats)
            out_rows += rows_for(summary, ev, outlier_step="with (removed)" if remove else "without (kept)",
                                 min_support=ms)
    outl = pd.DataFrame(out_rows)

    sig = significance([minsup, size])
    usage = llm_usage(args.logs)

    for name, df in [("stages", stages), ("size", size), ("minsup", minsup), ("outliers", outl),
                     ("significance", sig), ("llm_usage", usage)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    figures(stages, size, minsup, outl, usage)
    print(f"\nDone. Tables in {OUT.relative_to(ROOT)}, figures in {FIG.relative_to(ROOT)}")
    print(sig.to_string(index=False))


def figures(stages, size, minsup, outl, usage) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    png_algo_lines(minsup, "min_support", "runtime_s", "minimum support", "runtime (s, log scale)",
                   "Runtime vs. minimum support", FIG / "runtime_vs_minsup.png", log_y=True)
    png_algo_lines(minsup, "min_support", "memory_mb", "minimum support", "peak memory (MB)",
                   "Peak memory vs. minimum support", FIG / "memory_vs_minsup.png")
    png_algo_lines(size, "fraction", "runtime_s", "fraction of the invoices", "runtime (s)",
                   "Scalability: runtime vs. dataset size (min support 1 %)", FIG / "runtime_vs_size.png",
                   err="runtime_std")
    png_algo_lines(size, "fraction", "memory_mb", "fraction of the invoices", "peak memory (MB)",
                   "Scalability: memory vs. dataset size (min support 1 %)", FIG / "memory_vs_size.png")
    full = size[size["fraction"] == 1.0].set_index("algorithm")
    png_algo_bar(full["runtime_s"].to_dict(), "seconds", "Runtime, 100 % data, min support 1 %",
                 FIG / "runtime_bar.png")
    png_algo_bar(full["memory_mb"].to_dict(), "MB", "Peak memory, 100 % data, min support 1 %",
                 FIG / "memory_bar.png", fmt="{:.1f}")
    o = outl[outl["min_support"] == 0.01]
    png_grouped_bars(o, "outlier_step", "runtime_s", "outlier detection step", "runtime (s)",
                     "Runtime with / without outlier removal (min support 1 %)", FIG / "outliers_runtime.png")

    plt = _mpl()
    # itemsets and rules vs min support: identical for all algorithms -> one series each, no legend
    one = minsup[minsup["algorithm"] == "apriori"].sort_values("min_support")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, col, title in [(axes[0], "itemsets", "Frequent itemsets"), (axes[1], "rules", "Rules (conf ≥ 0.3)")]:
        ax.plot(one["min_support"], one[col], color="#257de0", linewidth=2, marker="o", markersize=5,
                markeredgecolor="white")
        ax.set_yscale("log")
        ax.set_xlabel("minimum support")
        ax.set_title(f"{title} (same for all 3 algorithms)", loc="left", fontsize=10)
        for x, y in zip(one["min_support"].iloc[[0, -1]], one[col].iloc[[0, -1]]):
            ax.annotate(f"{int(y):,}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "itemsets_rules_vs_minsup.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(one["min_support"], one["holdout_hit_rate_at_5"], color="#257de0", linewidth=2, marker="o",
            markersize=5, markeredgecolor="white")
    ax.set_xlabel("minimum support")
    ax.set_ylabel("hit-rate@5 on hold-out")
    ax.set_title("Recommendation quality vs. minimum support", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "hitrate_vs_minsup.png")
    plt.close(fig)

    # tool time of each task agent per dataset size (sequential blues = size)
    cols = ["data_filtering", "feature_extraction", "outlier_detection", "algorithm_execution", "evaluation"]
    blues = ["#a8cdf5", "#5c9fe9", "#1b5fb0"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.8 / len(SIZES)
    for j, (frac, color) in enumerate(zip(stages["fraction"], blues)):
        xs = [i + (j - 1) * width for i in range(len(cols))]
        ax.bar(xs, stages.iloc[j][cols].astype(float), width=width * 0.9, color=color, label=f"{frac:.0%} of invoices")
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=8)
    ax.set_ylabel("tool time (s)")
    ax.set_title("Tool time of each task agent vs. dataset size", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "agent_tool_time_vs_size.png")
    plt.close(fig)

    if not usage.empty:
        u = usage.set_index("agent")
        order = [a for a in ["main_agent", "data_transformation", "data_filtering", "feature_extraction",
                             "outlier_detection", "algorithm_execution", "evaluation"] if a in u.index]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, col, title in [(axes[0], "calls", "LLM calls per workflow"),
                               (axes[1], "llm_seconds", "LLM time per workflow (s)")]:
            ax.barh(range(len(order)), u.loc[order, col], height=0.5, color="#257de0")
            ax.set_yticks(range(len(order)), order, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="y", visible=False)
            for i, v in enumerate(u.loc[order, col]):
                ax.annotate(f"{v:g}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "llm_usage.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
