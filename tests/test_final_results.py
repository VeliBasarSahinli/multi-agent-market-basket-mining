"""The final answer: the results are written from the tool results, the LLM only adds a comment without numbers.
(No LLM is called. The texts are the real final answers of the live tests of 1 and 2 December 2026.)"""
import re

import pytest
from test_live_findings import DECIDE, PLAN, PREPARE, call, final, groq_error, scripted, start, text_of  # noqa: F401

from agents import final_results, main_agent
from agents.final_results import DETAILS, own_words, request_results, results_block, results_line
from agents.number_check import has_number, sentences, unsupported_numbers
from core import workspace
from tools import evaluation, mining

END = "\n\n" + DETAILS
RULES = {"mean_support": 0.0145, "mean_confidence": 0.5646, "median_lift": 12.337, "max_lift": 56.5, "share_lift_gt_1": 1.0}
HOLDOUT = {"rules_evaluated": 2700, "mean_test_confidence": 0.522, "hit_rate_at_5": 0.1267, "coverage": 0.5,
           "hit_rate_result": "47 of 371 tested hold-out baskets had their hidden item among the 5 recommended items"}


def result(min_support=0.01, itemsets=2207, rules=2810, **over):
    """What evaluate_results returns (10 % sample of the live test)."""
    return {"parameters": {"min_support": min_support, "min_confidence": 0.3, "max_len": None, "repeats": 1},
            "transactions": 1582, "holdout_baskets": 395, "all_algorithms_identical_output": True,
            "fastest_algorithm": "eclat", "lowest_memory_algorithm": "eclat",
            "algorithms": {a: {"frequent_itemsets": itemsets, "rules": rules, "runtime_seconds": t, "peak_memory_mb": m,
                               "rule_quality": dict(RULES), "holdout": dict(HOLDOUT)}
                           for a, t, m in (("apriori", 0.1469, 37.77), ("eclat", 0.0291, 1.19), ("fpgrowth", 0.0925, 10.24))},
            **over}


def mined(**kw):
    r = result(**kw)
    return {"input_file": "04_baskets_clean.json", "parameters": r["parameters"], "transactions": r["transactions"],
            "algorithms": {a: {k: v[k] for k in ("frequent_itemsets", "rules", "runtime_seconds", "peak_memory_mb")}
                           for a, v in r["algorithms"].items()}}


@pytest.fixture
def with_results(scripted, session, monkeypatch):  # noqa: F811
    """scripted(), but the last two agents leave the given tool results (None = the tool fails)."""
    plan = {"run_algorithms": [], "evaluate_results": []}
    original = main_agent.create_task_agent
    tools = {"algorithm_execution": "run_algorithms", "evaluation": "evaluate_results"}

    class WithResult(original):
        def run(self, task):
            t = tools.get(self.name)
            if t and plan[t]:
                r = plan[t].pop(0)
                if r is None:
                    session.ctx.tool_results[self.name].append({"tool": t, "ok": False, "error": "x"})
                    return "failed"
                session.ctx.tool_history.append({"tool": t, "ok": True, "result": r})
            return super().run(task)
    monkeypatch.setattr(main_agent, "create_task_agent", WithResult)

    def run(message, steps, mining_results=(), evaluations=(), **kw):
        plan["run_algorithms"], plan["evaluate_results"] = list(mining_results), list(evaluations)
        return scripted(message, steps, **kw)
    return run


ALL = PREPARE + DECIDE + [start("evaluation")]
A3 = ("The three algorithms produced identical frequent itemsets (2 207) and association rules (2 810).\n\n"
      "**Hold‑out evaluation** (395 test baskets)  \n- Hit‑rate: **371 of 395** baskets were correctly covered by the "
      "top‑5 recommended items (identical for all three algorithms).\n\nEclat is the most efficient algorithm.")


# ------------------------------------------------------------------ the results
def test_every_number_stands_next_to_its_label():
    text = results_block(result())
    assert "min support 1%, min confidence 0.3 · mined on 1,582 training baskets" in text
    assert "| Apriori | 2,207 | 2,810 | 0.1469 | 37.77 |" in text
    assert "| Eclat | 2,207 | 2,810 | 0.0291 | 1.19 |" in text
    assert "| FP-Growth | 2,207 | 2,810 | 0.0925 | 10.24 |" in text
    assert "Fastest: Eclat (0.0291 s), slowest: Apriori (0.1469 s). Lowest memory: Eclat (1.19 MB)." in text
    assert "Rules (all algorithms): mean confidence 0.5646, median lift 12.337, highest lift 56.5 (over all 2,810 rules)" in text
    assert "Hold-out test (all algorithms; 395 hold-out baskets in total): hit rate@5 12.67% (47 of 371 tested" in text
    assert "mean confidence on the hold-out baskets 0.522 (over the 2,700 rules whose left side occurs there)" in text
    assert "found exactly the same itemsets" in text


def test_block_of_the_real_tools(session):
    """The real mining and evaluation tools: every number of the block is in the tool result, and the other way round."""
    (workspace.root() / "03_items.csv").write_text("stock_code,description\n" + "".join(f"{c},Item {c}\n" for c in "ABCDEFGHIJ"))
    mining.run_algorithms(min_support=0.05, min_confidence=0.1, max_len=3)
    ev = evaluation.evaluate_results()
    text = results_block(ev)
    assert unsupported_numbers(text, [ev]) == []
    for a, v in ev["algorithms"].items():
        assert (f"| {final_results.LABEL[a]} | {v['frequent_itemsets']:,} | {v['rules']:,} | {v['runtime_seconds']} | "
                f"{v['peak_memory_mb']} |") in text
        assert v["holdout"]["hit_rate_result"] in text and f"median lift {v['rule_quality']['median_lift']}" in text
    fastest = re.search(r"Fastest: (\S+)", text).group(1)
    assert fastest == final_results.LABEL[ev["fastest_algorithm"]]


def test_different_results_are_listed_per_algorithm():
    r = result(all_algorithms_identical_output=False)
    r["algorithms"]["eclat"]["rule_quality"]["median_lift"] = 3.5
    r["algorithms"]["apriori"]["holdout"]["hit_rate_at_5"] = 0.2
    text = results_block(r)
    assert "did NOT find the same itemsets" in text and "Rules (Eclat): mean confidence 0.5646, median lift 3.5" in text
    assert "Rules (Apriori)" in text and "Hold-out test (Apriori; 395 hold-out baskets in total): hit rate@5 20.00%" in text


def test_one_algorithm_no_rules_no_memory_no_holdout():
    r = result(rules=0, itemsets=3, all_algorithms_identical_output=None, holdout_baskets=0)
    r["algorithms"] = {"eclat": r["algorithms"]["eclat"] | {"peak_memory_mb": None, "rule_quality": dict.fromkeys(RULES),
                                                            "holdout": {"rules_evaluated": 0}}}
    text = results_block(r)
    assert "| Eclat | 3 | 0 | 0.0291 | – |" in text and "Rules (Eclat): no rules found." in text
    assert "no hold-out baskets" in text and "Fastest" not in text and "same itemsets" not in text
    assert "None" not in text and "None" not in results_line(r).replace("None MB", "")


def test_options_are_named():
    r = result()
    r["parameters"] |= {"max_len": 2, "repeats": 3, "min_support": 0.07}
    assert "min support 7%, min confidence 0.3, itemsets of at most 2 items, runtime = median of 3 runs ·" in results_block(r)


def test_mining_without_evaluation_has_no_quality_lines():
    text = results_block(mined())
    assert "| Eclat | 2,207 | 2,810 | 0.0291 | 1.19 |" in text and "Fastest: Eclat" in text
    assert "Hold-out" not in text and "lift" not in text and "same itemsets" not in text


# ------------------------------------------------------------------ the whole answer
def test_wrong_label_of_run_a3_cannot_reach_the_user(with_results, session):
    answer, _ = with_results("go", ALL + [final(A3)], [mined()], [result()])
    assert "371 of 395" not in answer and "47 of 371 tested hold-out baskets" in answer
    assert answer == "Eclat is the most efficient algorithm.\n\n" + results_block(result()) + END
    event = [e for e in session.ctx.events.events if e.kind == "chat_main"][-1]
    assert event.text == answer and "371 of 395" in event.data["written_by_llm"]       # the log keeps what the LLM wrote


@pytest.mark.parametrize("text", ["We have evaluation done. Need final answer summary.",
                                  "We have all steps, now give final answer."])
def test_leaked_thought_of_runs_a1_and_c1_is_not_shown(with_results, text):
    answer, _ = with_results("go", ALL + [final(text)], [mined()], [result()])
    assert answer == results_block(result()) + END


def test_numbers_of_the_llm_cost_no_extra_llm_call_and_no_warning(with_results):
    answer, _ = with_results("go", ALL + [final("There are 77,777 rules. Eclat was the fastest.")], [mined()], [result()])
    assert "77,777" not in answer and "Not verified" not in answer and answer.startswith("Eclat was the fastest.\n\n**Results")


def test_results_are_given_if_the_llm_fails_after_the_evaluation(with_results):
    answer, _ = with_results("go", ALL + [groq_error("")], [mined()], [result()])
    assert answer.startswith("I stopped here because") and answer.endswith(results_block(result()))


def test_only_the_mining_ran(with_results):
    answer, _ = with_results("go", PREPARE + DECIDE + [final("Done."), final("Done with 5 rules.")], [mined()])
    assert results_block(mined()) in answer and "5 rules" not in answer and "Not run yet: evaluation" in answer


def test_a_request_without_results_keeps_the_llms_answer(with_results, session):
    session.ctx.tool_history.append({"tool": "filter_records", "ok": True, "result": {"rows_after": 522504}})
    answer, _ = with_results("How many rows?", [final("There are 522,504 rows.")])
    assert answer == "There are 522,504 rows."


def test_number_check_still_works_without_results(with_results):
    answer, _ = with_results("How many rows?", [final("There are 77,777 rows."), final("There are 77,777 rows.")])
    assert "Not verified: 77777" in answer


# ------------------------------------------------------------------ only the results of this request
def test_failed_evaluation_does_not_show_the_results_of_the_request_before(with_results):
    with_results("go", ALL + [final("Done.")], [mined()], [result()])
    answer, _ = with_results("again with 5%", [start("evaluation"), final("It failed.")], [], [None])
    assert answer == "It failed."


def test_follow_up_shows_only_its_own_result(with_results):
    with_results("go", ALL + [final("Done.")], [mined()], [result()])
    low = result(0.005, 4074, 7961)
    answer, _ = with_results("0.5%", [start("algorithm_execution"), start("evaluation"), final("Done again.")],
                             [mined(min_support=0.005, itemsets=4074, rules=7961)], [low])
    assert answer == "Done again.\n\n" + results_block(low) + END and "2,207" not in answer


def test_two_runs_in_one_request_are_both_shown(with_results):
    low = result(0.005, 4074, 7961)
    steps = [start("algorithm_execution"), start("evaluation"), final("Both done.")]
    answer, _ = with_results("1% and 0.5%", ALL + steps, [mined(), mined(min_support=0.005, itemsets=4074, rules=7961)],
                             [result(), low])
    assert answer == "Both done.\n\n" + results_block(result()) + "\n\n" + results_block(low) + END


def test_repeated_run_with_the_same_parameters_is_shown_once(with_results):
    second = result()
    second["algorithms"]["eclat"]["runtime_seconds"] = 0.05
    steps = [start("algorithm_execution"), start("evaluation"), final("Done.")]
    answer, _ = with_results("go", ALL + steps, [mined(), mined()], [result(), second])
    assert answer == "Done.\n\n" + results_block(second) + END


@pytest.mark.parametrize("history,expected", [
    (["evaluate_results"], ["evaluate_results"]),
    (["run_algorithms", "evaluate_results", "preview_table"], ["evaluate_results"]),
    (["run_algorithms"], ["run_algorithms"]),
    (["run_algorithms", "preview_table"], ["run_algorithms"]),
    (["run_algorithms", "filter_records"], []),                          # the data changed afterwards
    (["run_algorithms", "apply_outlier_decision"], []),
    (["evaluate_results", "run_algorithms"], ["run_algorithms"]),        # mined again, not evaluated again
    (["filter_records", "build_baskets"], []), ([], []),
])
def test_request_results(session, history, expected):
    values = {"evaluate_results": result(), "run_algorithms": mined()}
    session.ctx.tool_history += [{"tool": "evaluate_results", "ok": True, "result": result(0.5)}]      # earlier request
    session.ctx.history_at = 1
    session.ctx.tool_history += [{"tool": t, "ok": True, "result": values.get(t, {})} for t in history]
    assert request_results() == [values[t] for t in expected]


def test_the_latest_result_comes_last(session):
    """... because that is the one on the Results & Analysis screen."""
    low = result(0.005, 4074, 7961)
    for last, tool in ((mined(), "run_algorithms"), (result(), "evaluate_results")):
        session.ctx.tool_history[:] = [{"tool": "evaluate_results", "ok": True, "result": result()},
                                       {"tool": "evaluate_results", "ok": True, "result": low},
                                       {"tool": tool, "ok": True, "result": last}]
        assert request_results() == [low, last]


def test_next_request_knows_the_results(with_results):
    """The answer of the LLM has no numbers any more, so the summary of earlier requests must carry them."""
    with_results("go", ALL + [final("Done.")], [mined()], [result()])
    answer, sent = with_results("What was the hit rate?", [final("It was 12.67 % (47 of 371).")])
    first_call = str(sent[0][1].content)
    assert "47 of 371 tested hold-out baskets" in first_call and "Eclat 2207 itemsets, 2810 rules" in first_call
    assert answer == "It was 12.67 % (47 of 371)."
    for i in range(6):                                                    # ... and it stays small
        _, sent = with_results(f"{i} " + "long text " * 60, [start("algorithm_execution"), start("evaluation"),
                                                             final("Done.")], [mined()], [result()])
    assert len(str(sent[0][1].content)) < 6000


# ------------------------------------------------------------------ the comment of the LLM
C3 = ("**Summary (English)**  \n\n- **Frequent itemsets found:** 2 077 (identical for Apriori, Eclat, FP‑Growth)  \n\n"
      "**Performance**  \n| Algorithm | Runtime (s) | Fastest? |\n|---|---|---|\n| **Eclat** | 0.19 | ✅ |\n\n"
      "**Hold‑out evaluation (5‑item recommendation)**  \n- Hit‑rate@5: 13.07 % (392 of 3 000 sampled hold‑out baskets "
      "had the hidden item among the top‑5 recommended items).  \n\n**Key take‑away**  \nAll three algorithms produce the "
      "same frequent itemsets and rules, but **Eclat** is by far the fastest and uses the least memory. Details are "
      "available on the **Results & Analysis** screen.")
D3 = ("Here is a concise summary of the association‑rule mining results:\n\n- **Rule quality** – Mean confidence ≈ 0.565 "
      "and the top‑10 rules have median lift ≈ 12.3 for all methods.  \n- **Hold‑out performance** – On the 395 test "
      "baskets, the top‑5 recommended items hit the hidden item in 47 cases (12.7 % hit‑rate) for every algorithm.  \n\n"
      "Thus, **Eclat** is the most efficient while delivering identical results to Apriori and FP‑Growth. Detailed "
      "tables are available on the **Results & Analysis** screen.")
D1 = ("### Outlier detection (phase detect)  \n- Detected outlier baskets: **41** in the training set.  \n"
      "- **Fastest algorithm:** **Eclat** (0.0289 s).  \n- **Most memory‑efficient:** **Eclat**")


@pytest.mark.parametrize("text,shown", [
    (C3, "All three algorithms produce the same frequent itemsets and rules, but Eclat is by far the fastest and uses the "
         "least memory. Details are available on the Results & Analysis screen."),
    (D3, "Thus, Eclat is the most efficient while delivering identical results to Apriori and FP‑Growth. Detailed tables "
         "are available on the Results & Analysis screen."),
    (D1, ""), (A3, "Eclat is the most efficient algorithm."),
    ('{\n "approval_key": "outlier_removal",\n "question": "Shall I remove these outliers?"\n}', ""),
    ("Eclat was twice as fast as Apriori. Eclat won.", "Eclat won."),
    ("Apriori took three times as long. Done.", "Done."), ("Roughly half of the rules are useful. Done.", "Done."),
    ("Fifty-seven baskets were removed. Done.", "Done."), ("Twelve percent were hits. Done.", "Done."),
    ("Eclat, Apriori'den iki kat hızlı. Eclat en hızlısı.", "Eclat en hızlısı."),
    ("The hit rate is approx. 13 %. Eclat won.", "Eclat won."), ("Eclat vs. 3 others. Eclat won.", "Eclat won."),
    ("**Eclat is the best (0.1 s). It wins.**", "It wins."), ("1. Eclat won.\n2. Apriori lost.", "Eclat won. Apriori lost."),
    ("Üç algoritma aynı sonucu buldu. En hızlısı Eclat'tı.", "Üç algoritma aynı sonucu buldu. En hızlısı Eclat'tı."),
    ("", ""),
    # a real report of round 1: placeholders instead of the numbers
    ("Detection was performed. The threshold identified was [threshold value from tool], and a total of [outlier count] "
     "baskets were flagged as outliers. It took <runtime> seconds. There are {n} rules.", "Detection was performed."),
    ("The rule is size <= limit, so a > b. Eclat won.", "The rule is size <= limit, so a > b. Eclat won."),
])
def test_own_words(text, shown):
    assert own_words(text) == shown and not has_number(own_words(text))


@pytest.mark.parametrize("text,shown", [
    # live round 4: a leaked prefix, a file name of the workspace (its 04 is no result), a size judged by the LLM
    ("answer: The algorithms ran. All agree.", "The algorithms ran. All agree."),
    ('final_answer: {\n  "answer": "All produced the same itemsets. Eclat took 0.1 s."\n}', "All produced the same itemsets."),
    ("**final_answer**:  \nAll agree.", "All agree."), ('{"answer": "All agree."}', "All agree."),
    ('{"question": "Shall I remove them?"}', ""), ('answer: {"answer": ', ""),
    ("Final answer: Eclat won.", "Eclat won."), ("**Report:** Eclat won.", "Eclat won."),
    ("The answer is clear: Eclat won.", "The answer is clear: Eclat won."),
    ("The clean baskets were saved to 04_baskets_clean.json.", "The clean baskets were saved to 04_baskets_clean.json."),
    ("The rules are in 05_mining now. It found 04 rules.", "The rules are in 05_mining now."),
    ("Apriori and FP-Growth had slightly higher runtimes and memory usage.",
     "Apriori and FP-Growth had higher runtimes and memory usage."),
    ("Eclat was notably faster and used far less memory.", "Eclat was faster and used less memory."),
    ("Eclat was significantly faster.", "Eclat was faster."), ("How much memory it used is shown below.",) * 2,
    ("Eclat was much faster than Apriori by 3 s.", ""),
])
def test_own_words_of_live_round_4(text, shown):
    assert own_words(text) == shown


@pytest.mark.parametrize("text", ["All three algorithms found the same itemsets.", "One agent was skipped.",
                                  "Sometimes Eclat is faster.", "The binary search is quick.", "The run times are similar.",
                                  "The combined result is good.", "Weight and height are features."])
def test_ordinary_words_are_no_numbers(text):
    assert not has_number(text)


def test_sentences_keep_abbreviations_together():
    assert sentences("A vs. B is close. C, e.g. D, wins!\nE") == ["A vs. B is close.", "C, e.g. D, wins!", "E"]


def test_prompt_asks_for_words_only():
    from agents.prompts import MAIN_AGENT_INSTRUCTIONS
    assert "WITHOUT any number" in MAIN_AGENT_INSTRUCTIONS and "added automatically" in MAIN_AGENT_INSTRUCTIONS


# ------------------------------------------------------------------ claims about the fastest / slowest / leanest algorithm
RUN = [{"algorithms": {"apriori": {"runtime_seconds": 0.3428, "peak_memory_mb": 20.99},
                       "eclat": {"runtime_seconds": 0.105, "peak_memory_mb": 4.74},
                       "fpgrowth": {"runtime_seconds": 0.3293, "peak_memory_mb": 64.55}}}]


@pytest.mark.parametrize("sentence,holds", [
    # live round of 6 December 2026
    ("All three methods produced the same set of frequent itemsets and association rules, with Eclat completing the "
     "fastest, Apriori next, and FP\u2011Growth the slowest, while FP\u2011Growth consumed the most memory.", False),
    ("Eclat was the fastest and used the least memory, while apriori ran fastest in terms of runtime.", False),
    ("Eclat was the quickest and used the least memory, while Apriori was the slowest.", True),
    ("Eclat ran fastest and used the least memory, while Apriori was the slowest and fpgrowth was intermediate.", True),
    ("The three algorithms produced identical rules, with eclat being the fastest and most memory\u2011efficient.", True),
    ("Eclat proved fastest and most memory-efficient, followed by FP-Growth and then Apriori.", True),
    ("Eclat was the fastest, Apriori the slowest and FP-Growth used the most memory.", True),
    ("Eclat was the slowest.", False), ("Apriori used the most memory.", False), ("FP-Growth took the longest.", False),
    ("FP-Growth used the most memory.", True), ("Apriori took the longest; Eclat was fastest.", True),
    ("Apriori and FP-Growth were the slowest.", True), ("Apriori, FP-Growth and Eclat ran.", True),
    ("FP-Growth was the second fastest.", True), ("All produced the same rules.", True),
    ("Eclat was faster and more memory efficient, while FP\u2011Growth fell between Apriori and Eclat.", True),
    ("Apriori used more memory than Eclat.", True), ("Apriori was the most memory\u2011intensive.", False),
    ("Eclat was the most memory efficient.", True), ("FP-Growth was the most memory-efficient.", False),
])
def test_claims_about_the_algorithms(sentence, holds):
    from agents.claim_check import claims_hold
    assert claims_hold(sentence, RUN) is holds
    assert claims_hold(sentence, []) is True                          # nothing to compare with: nothing is dropped
    assert (own_words(sentence, RUN) != "") is holds


def test_claim_must_hold_for_every_result():
    other = [{"algorithms": {"apriori": {"runtime_seconds": 0.1}, "eclat": {"runtime_seconds": 0.2}}}]
    assert own_words("Eclat was the fastest. Done.", RUN) == "Eclat was the fastest. Done."
    assert own_words("Eclat was the fastest. Done.", RUN + other) == "Done."


def test_at_most_three_sentences_and_a_missing_space():
    text = ("All three agree. Eclat was faster.The data were prepared. The baskets were built. Eclat won again.")
    assert own_words(text) == "All three agree. Eclat was faster. The data were prepared."
    assert own_words('final_answer({"answer": "The baskets were kept."})') == "The baskets were kept."
