"""Screen 3 – Results & Analysis: side-by-side measures of the three algorithms, output examples
(rules, itemsets), charts, experiment results, LLM usage, and export of tables and figures."""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import streamlit as st

from core.config import EXPORTS, WORKSPACE
from gui import style
from gui.charts import (ALGO_LABEL, ALGO_ORDER, algo_bar, algo_lines, grouped_bars, png_algo_bar, png_grouped_bars,
                        rule_scatter)
from gui.session import get_session

EXP_DIR = EXPORTS / "experiments"
MAX_DOTS = 3000     # rules drawn in the scatter chart (Altair embeds the rows in the page)


def _dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001
        return False


def _comparison_table(ev: dict) -> pd.DataFrame:
    rows = {}
    for a, v in ev["algorithms"].items():
        rows[ALGO_LABEL.get(a, a)] = {
            "runtime (s)": v["runtime_seconds"], "peak memory (MB)": v["peak_memory_mb"],
            "frequent itemsets": v["frequent_itemsets"], "rules": v["rules"],
            "mean support": v["rule_quality"]["mean_support"], "mean confidence": v["rule_quality"]["mean_confidence"],
            "median lift": v["rule_quality"]["median_lift"], "max lift": v["rule_quality"]["max_lift"],
            "hold-out mean confidence": v["holdout"].get("mean_test_confidence"),
            "hold-out rules with lift > 1": v["holdout"].get("share_rules_test_lift_gt_1"),
            "hold-out hit-rate@5": v["holdout"].get("hit_rate_at_5"),
            "hold-out coverage": v["holdout"].get("coverage"),
        }
    return pd.DataFrame(rows)


FORMATS = {"runtime (s)": "{:.4f}", "peak memory (MB)": "{:.2f}", "frequent itemsets": "{:,.0f}", "rules": "{:,.0f}",
           "mean support": "{:.4f}", "mean confidence": "{:.4f}", "median lift": "{:.2f}", "max lift": "{:.2f}",
           "hold-out mean confidence": "{:.4f}", "hold-out rules with lift > 1": "{:.1%}",
           "hold-out hit-rate@5": "{:.2%}", "hold-out coverage": "{:.1%}"}


def _shown(table: pd.DataFrame) -> pd.DataFrame:
    """The comparison table as text (the export keeps the plain numbers)."""
    rows = {name: ["–" if pd.isna(v) else FORMATS.get(name, "{}").format(v) for v in row]
            for name, row in table.iterrows()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(table.columns))


def render() -> None:
    style.page_title("Results & Analysis", "The three algorithms side by side, the rules they found and the experiments")
    ev_file = WORKSPACE / "06_evaluation.json"
    sum_file = WORKSPACE / "05_mining" / "summary.json"
    if not ev_file.exists() or not sum_file.exists():
        st.info("No results yet: run the workflow on screen 2 (the Algorithm Execution and Evaluation agents "
                "write their results to the workspace).")
        t1, t2 = st.tabs(["Performance experiments", "LLM usage"])
        with t1:
            _experiments()
        with t2:
            _llm_usage()
        return
    ev = json.loads(ev_file.read_text())
    summary = json.loads(sum_file.read_text())
    table = _comparison_table(ev)
    algos = [a for a in ALGO_ORDER if a in ev["algorithms"]]
    _headline(ev, summary)
    t1, t2, t3, t4, t5 = st.tabs(["Comparison", "Rules and itemsets", "Performance experiments", "LLM usage", "Export"])
    with t1:
        _comparison(ev, table, algos)
    with t2:
        _output_examples(ev, algos)
    with t3:
        _experiments()
    with t4:
        _llm_usage()
    with t5:
        _export(ev, table, algos)


def _headline(ev: dict, summary: dict) -> None:
    p = ev["parameters"]
    c = st.columns(5)
    c[0].metric("Training baskets", f"{ev['transactions']:,}")
    c[1].metric("Min support / confidence", f"{p['min_support']:.2%} / {p['min_confidence']:.2f}")
    first = next(iter(ev["algorithms"].values()))
    c[2].metric("Frequent itemsets", f"{first['frequent_itemsets']:,}")
    c[3].metric("Rules", f"{first['rules']:,}")
    c[4].metric("Fastest", ALGO_LABEL.get(ev["fastest_algorithm"], ev["fastest_algorithm"]))
    holdout = ev.get("holdout_baskets", ev.get("test_baskets"))   # "test_baskets": files written before the rename
    identical = ev["all_algorithms_identical_output"]
    same = {None: "n/a (one algorithm)", True: "yes", False: "no"}[identical]
    agreement = " · ".join(f"{pair} {v:g}" for pair, v in (ev["itemset_agreement_jaccard"] or {}).items())
    st.caption(f"Input: `{summary['input_file']}` · hold-out baskets: {holdout:,} · identical output of all "
               f"algorithms: **{same}**" + (f" (Jaccard: {agreement})" if agreement else ""))


def _comparison(ev: dict, table: pd.DataFrame, algos: list[str]) -> None:
    st.dataframe(_shown(table), width="stretch", height="content")
    if ev.get("runtime_significance"):
        s = ev["runtime_significance"]
        st.caption(f"{s['test']}: χ² = {s['statistic']}, p = {s['p_value']:.4g} → "
                   f"{'significant' if s['significant_at_0.05'] else 'not significant'} at α = 0.05")
    dark = _dark()
    perf = pd.DataFrame([{"algorithm": a, "runtime_s": ev["algorithms"][a]["runtime_seconds"],
                          "memory_mb": ev["algorithms"][a]["peak_memory_mb"] or 0} for a in algos])
    by_len = pd.DataFrame([{"algorithm": a, "length": int(k), "itemsets": n}
                           for a in algos for k, n in ev["algorithms"][a]["itemsets_by_length"].items()])
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.altair_chart(algo_bar(perf, "runtime_s", "Runtime (s, median)", dark=dark), width="stretch")
    c2.altair_chart(algo_bar(perf, "memory_mb", "Peak memory (MB)", fmt=".1f", dark=dark), width="stretch")
    c3.altair_chart(grouped_bars(by_len, "length", "itemsets", "itemset length", "itemsets",
                                 "Frequent itemsets by length", dark), width="stretch")


def _output_examples(ev: dict, algos: list[str]) -> None:
    algo = st.radio("Algorithm", algos, format_func=ALGO_LABEL.get, horizontal=True)
    rules = pd.read_parquet(WORKSPACE / "05_mining" / f"{algo}_rules.parquet")
    itemsets = pd.read_parquet(WORKSPACE / "05_mining" / f"{algo}_itemsets.parquet")
    f1, f2, f3 = st.columns(3)
    min_lift = f1.slider("min lift", 0.0, float(max(1.0, rules["lift"].max() if len(rules) else 1)), 1.0)
    min_conf = f2.slider("min confidence", 0.0, 1.0, float(ev["parameters"]["min_confidence"]))
    word = f3.text_input("product contains", "")
    view = rules[(rules["lift"] >= min_lift) & (rules["confidence"] >= min_conf)]
    if word:
        hit = lambda c: view[c].str.contains(word, case=False, regex=False)  # noqa: E731
        view = view[hit("antecedent_text") | hit("consequent_text")]
    st.write(f"{len(view):,} of {len(rules):,} rules")
    st.dataframe(view[["antecedent_text", "consequent_text", "support", "confidence", "lift", "leverage", "conviction"]]
                 .rename(columns={"antecedent_text": "if a customer buys", "consequent_text": "they also buy"}),
                 width="stretch", height=320, hide_index=True)
    if len(view):
        st.altair_chart(rule_scatter(view[["antecedent_text", "consequent_text", "support", "confidence", "lift"]]
                                     .head(MAX_DOTS), _dark()), width="stretch")
        if len(view) > MAX_DOTS:
            st.caption(f"The chart shows the first {MAX_DOTS:,} of these {len(view):,} rules (highest lift first).")
    with st.expander("Frequent itemsets"):
        st.dataframe(itemsets[["itemset", "length", "count", "support"]], width="stretch", height=280, hide_index=True)
    with st.expander("Top rules per algorithm (from the Evaluation agent)"):
        for a in algos:
            st.markdown(f"**{ALGO_LABEL[a]}**")
            for line in ev["algorithms"][a]["top_rules"]:
                st.markdown(f"- {line}")


def _csv(name: str, columns: dict[str, str] | None = None) -> pd.DataFrame:
    """A result table of the experiments, with readable column names."""
    df = pd.read_csv(EXP_DIR / f"{name}.csv")
    if "algorithm" in df:
        df["algorithm"] = df["algorithm"].replace(ALGO_LABEL)
    return df if columns is None else df[list(columns)].rename(columns=columns)


def _experiments() -> None:
    files = {name: EXP_DIR / f"{name}.csv" for name in ("minsup", "size", "outliers", "stages", "significance")}
    if not any(f.exists() for f in files.values()):
        st.caption("Performance experiments: run `python experiments/run_experiments.py` to fill this section.")
        return
    st.caption("Measured with `python experiments/run_experiments.py` (the tools of the agents without the LLM, repeated "
               "runs); independent of the workflow above.")
    dark = _dark()
    if files["minsup"].exists():
        st.markdown("**Effect of the main parameter (minimum support)**")
        d = pd.read_csv(files["minsup"])
        l, r = st.columns(2, gap="large")
        l.altair_chart(algo_lines(d, "min_support", "runtime_s", "minimum support", "runtime (s)", log_y=True, dark=dark)
                       .properties(title="Runtime vs. minimum support"), width="stretch")
        r.altair_chart(algo_lines(d, "min_support", "memory_mb", "minimum support", "peak memory (MB)", dark=dark)
                       .properties(title="Peak memory vs. minimum support"), width="stretch")
        one = d[d["algorithm"] == ALGO_ORDER[0]].sort_values("min_support", ascending=False)
        st.dataframe(one[["min_support", "itemsets", "rules", "mean_confidence", "median_lift", "holdout_hit_rate_at_5"]]
                     .rename(columns={"min_support": "min support", "mean_confidence": "mean confidence",
                                      "median_lift": "median lift", "holdout_hit_rate_at_5": "hold-out hit-rate@5"}),
                     width="stretch", hide_index=True)
        st.caption("Itemsets, rules and quality are the same for all three algorithms.")
    if files["size"].exists():
        st.markdown("**Scalability (dataset size)**")
        d = pd.read_csv(files["size"])
        l, r = st.columns(2, gap="large")
        l.altair_chart(algo_lines(d, "fraction", "runtime_s", "fraction of the dataset", "runtime (s)", dark=dark)
                       .properties(title="Runtime vs. data size"), width="stretch")
        r.altair_chart(algo_lines(d, "fraction", "memory_mb", "fraction of the dataset", "peak memory (MB)", dark=dark)
                       .properties(title="Peak memory vs. data size"), width="stretch")
    if files["stages"].exists():
        st.markdown("**Tool time of each task agent for different dataset sizes (s)**")
        st.dataframe(_csv("stages"), width="stretch", hide_index=True)
    if files["outliers"].exists():
        st.markdown("**Effect of the outlier detection step**")
        st.dataframe(_csv("outliers", {"outlier_step": "outlier step", "min_support": "min support",
                                       "algorithm": "algorithm", "transactions": "baskets", "runtime_s": "runtime (s)",
                                       "memory_mb": "peak memory (MB)", "itemsets": "itemsets", "rules": "rules",
                                       "mean_confidence": "mean confidence", "median_lift": "median lift",
                                       "holdout_hit_rate_at_5": "hold-out hit-rate@5"}),
                     width="stretch", hide_index=True)
    if files["significance"].exists():
        st.markdown("**Statistical significance of the runtime differences**")
        st.dataframe(_csv("significance"), width="stretch", hide_index=True)
    figs = sorted((EXPORTS / "figures").glob("*.png"))
    if figs:
        with st.expander(f"Figures ({len(figs)} PNG files in exports/figures)"):
            cols = st.columns(3)
            for i, f in enumerate(figs):
                cols[i % 3].image(str(f), caption=f.name)


def _llm_usage() -> None:
    session = get_session()
    _, status, _ = session.events.snapshot()
    rows = [{"agent": a, "LLM calls": s["llm_calls"], "LLM time (s)": round(s["llm_seconds"], 1),
             "tool time (s)": round(s["tool_seconds"], 1), "agent time (s)": round(style.seconds_so_far(s), 1),
             "input tokens": s["input_tokens"], "output tokens": s["output_tokens"], "runs": s["runs"]}
            for a, s in status.items() if s["llm_calls"] or s["runs"]]
    st.markdown("**This session**")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.caption("No LLM calls in this session yet.")
    if (EXP_DIR / "llm_usage.csv").exists():
        st.markdown("**Average over the logged example sessions**")
        st.dataframe(_csv("llm_usage"), width="stretch", hide_index=True)


def _export(ev: dict, table: pd.DataFrame, algos: list[str]) -> None:
    c1, c2, c3 = st.columns(3)
    c1.download_button("evaluation.json", json.dumps(ev, indent=1), "evaluation.json", "application/json")
    c2.download_button("comparison.csv", table.to_csv(), "comparison.csv", "text/csv")
    if c3.button("Save figures + tables to exports/"):
        out = EXPORTS / "results"
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "comparison.csv")
        for a in algos:
            pd.read_parquet(WORKSPACE / "05_mining" / f"{a}_rules.parquet").drop(columns=["antecedent", "consequent"]) \
                .to_csv(out / f"{a}_rules.csv", index=False)
        png_algo_bar({a: ev["algorithms"][a]["runtime_seconds"] for a in algos}, "seconds",
                     "Runtime (median)", out / "runtime.png")
        png_algo_bar({a: ev["algorithms"][a]["peak_memory_mb"] or 0 for a in algos}, "MB",
                     "Peak memory", out / "memory.png", fmt="{:.1f}")
        by_len = pd.DataFrame([{"algorithm": a, "length": k, "itemsets": n}
                               for a in algos for k, n in ev["algorithms"][a]["itemsets_by_length"].items()])
        png_grouped_bars(by_len, "length", "itemsets", "itemset length", "frequent itemsets",
                         "Frequent itemsets by length", out / "itemsets_by_length.png")
        st.success(f"Saved to {out.relative_to(EXPORTS.parent)}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in EXPORTS.rglob("*"):
            if f.is_file() and "workspace" not in f.parts and f.suffix in (".csv", ".png", ".json"):
                z.write(f, f.relative_to(EXPORTS.parent))
        z.write(WORKSPACE / "06_evaluation.json", "workspace/06_evaluation.json")
    st.download_button("Download everything (zip)", buf.getvalue(), "results.zip", "application/zip")
