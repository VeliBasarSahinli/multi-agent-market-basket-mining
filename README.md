<div align="center">

# 🧺 Multi-Agent Market Basket Mining

**An LLM-orchestrated data science pipeline that mines "customers also bought" rules from 540K e-commerce transactions, with hand-written Apriori, Eclat and FP-Growth implementations compared under identical conditions.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![smolagents](https://img.shields.io/badge/agents-smolagents%201.26-FFD21E?logo=huggingface&logoColor=black)
![LiteLLM](https://img.shields.io/badge/LLM-LiteLLM%20·%20Groq-F55036)
![Streamlit](https://img.shields.io/badge/GUI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-430%20passing-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

<img src="docs/screenshots/07_workflow_finished.png" alt="Workflow Runner after a complete run" width="100%">

</div>

You describe the task in plain language. A **main agent** turns it into a plan, waits for your approval and starts
**six specialised task agents** one after another: transformation, filtering, feature extraction, outlier detection,
algorithm execution and evaluation. The agents share data through files on disk, so **the dataset never goes into an LLM prompt**.
Every number in a report or in the final answer is **written by code from tool results**. The language model chooses
what happens next, but it never supplies the numbers.

---

## Table of contents

- [Highlights](#highlights)
- [Quick start](#quick-start)
- [A walk through the app](#a-walk-through-the-app)
  - [Screen 1: Dataset Manager](#screen-1-dataset-manager)
  - [Screen 2: Workflow Runner & Agent Monitor](#screen-2-workflow-runner--agent-monitor)
  - [Screen 3: Results & Analysis](#screen-3-results--analysis)
- [Architecture](#architecture)
- [The data pipeline, agent by agent](#the-data-pipeline-agent-by-agent)
- [Algorithms](#algorithms)
  - [Apriori](#1-apriori-baseline)
  - [Eclat](#2-eclat-alternative)
  - [FP-Growth](#3-fp-growth-advanced)
  - [Association rules and their measures](#association-rules-and-their-measures)
  - [Outlier detection](#outlier-detection-iqr--log-z-score)
  - [Evaluation methods](#evaluation-methods)
- [Results](#results)
- [Keeping the LLM honest: guardrails in code](#keeping-the-llm-honest-guardrails-in-code)
- [Testing](#testing)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Authors](#authors)
- [License](#license)

---

## Highlights

| | |
|---|---|
| 🤖 **Real multi-agent orchestration** | One orchestrator plus six task agents built on [smolagents](https://github.com/huggingface/smolagents) `ToolCallingAgent`. The orchestrator's only tools are `start_task_agent` and `ask_user`, so it cannot touch data, and a task agent cannot start another agent. |
| 🧑‍⚖️ **Human in the loop** | Nothing runs until you approve the plan. Outliers are removed only after a clear "yes", typed or clicked. An unclear answer such as *"yes, but without FP-Growth"* approves nothing. |
| ⛏️ **Three algorithms, written from scratch** | Apriori, Eclat and FP-Growth in plain Python, tested against `mlxtend`. Each one runs in **its own fresh process** so runtime and memory are measured under the same conditions. |
| 📏 **Rigorous evaluation** | Hold-out split by invoice, leave-one-out **hit-rate@5** recommender test, Jaccard agreement between algorithms, and **Friedman + Wilcoxon (Holm)** tests on the runtimes. |
| 🛡️ **Numbers come from code** | Rules enforced in code, not in the prompt: approved parameters only, no early finish, no made-up numbers, no wrong "fastest" claims, and more. |
| 🔎 **Full observability** | A live agent monitor shows every message between agents and every tool call, and logs each LLM call with its prompt, answer, latency and tokens to `logs/<session>/`. |
| 🔌 **Any LLM** | Uses LiteLLM, so you can switch the default Groq `gpt-oss-120b` / `gpt-oss-20b` to Claude, GPT, Gemini or a local Ollama model with one line in `.env`. |
| ✅ **430 offline tests** | A scripted fake LLM drives the real agents, tools, checks and GUI end to end in about 10 s, with no API key and no internet. |

---

## Quick start

```bash
# 1. clone and install
git clone https://github.com/VeliBasarSahinli/multi-agent-market-basket-mining.git
cd multi-agent-market-basket-mining
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. get the dataset (UCI Online Retail, ~23 MB) -> data/raw/online_retail.xlsx
python scripts/download_data.py

# 3. add an LLM key (free Groq key: https://console.groq.com)
cp .env.example .env        # then edit GROQ_API_KEY=...

# 4. run the app
streamlit run gui/app.py
```

Open <http://localhost:8501>, go to **2 · Workflow Runner**, click the first example request and approve the plan.
A full run takes about a minute on the free Groq tier.

<details>
<summary><b>Other ways to run it</b></summary>

| What | Command |
|---|---|
| Chat with the main agent in the terminal | `python main.py` |
| One-shot run that answers every question with "yes" | `python main.py --yes "Apply association rule mining with min support 1%"` |
| Test suite (no LLM, no internet, ~10 s) | `python -m pytest -q` |
| Performance experiments (~3–5 min, keep the machine idle) | `python experiments/run_experiments.py` |
| Same, quick smoke test | `python experiments/run_experiments.py --quick` |
| Redraw the architecture diagram | `python docs/make_diagram.py` |

</details>

---

## A walk through the app

The GUI has three screens. All screenshots below come from **one live run** with the default Groq models.

### Screen 1: Dataset Manager

Explore the raw data before any agent touches it: summary metrics, the distribution of countries, products, months and
basket sizes, a per-column feature table, and a filterable sample browser. After the workflow has run, you can switch the
data source to the outputs of Agent 1 or Agent 2 and compare them with the raw data.

<img src="docs/screenshots/01_dataset_overview.png" alt="Dataset Manager - distributions" width="100%">

The data has **541,909 rows, 25,900 invoices, 4,070 products and 38 countries** (Dec 2010 – Dec 2011). The UK accounts for
91.4% of the rows, so the chart shows it as a number and draws the other countries. The basket-size histogram already
shows the long tail that the outlier agent deals with later (median 10 items, maximum 1,110).

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02_dataset_explore.png" alt="Filter and explore samples"></td>
<td width="50%"><img src="docs/screenshots/03_item_catalogue.png" alt="Item catalogue and workspace files"></td>
</tr>
<tr>
<td><b>Filter and explore samples</b>: filter by country, description text, or a stock-code / invoice prefix.</td>
<td><b>Items and files</b>: the item catalogue built by Agent 3 (support of each product) and the status of every shared workspace file.</td>
</tr>
</table>

### Screen 2: Workflow Runner & Agent Monitor

This screen is the control room. At the top, a pipeline of cards shows each agent's status (`waiting / running / done /
failed / skipped`) with its time and number of LLM calls. On the left is the conversation with the main agent. On the
right are the actual messages exchanged between the main agent and the task agents.

**① The plan.** The request *"Apply association rule mining ... minimum support 1% and minimum confidence 0.3. Remove
abnormal baskets and compare the three algorithms."* becomes a numbered plan with explicit parameters. No agent can start
until you press **Approve** or type a clear yes.

<img src="docs/screenshots/04_plan_approval.png" alt="Plan approval" width="100%">

**② Agents at work.** The main agent starts **exactly one** task agent at a time, reads its report and decides what to
do next: continue, retry or stop. Each report on the right is written **from the tool result** (rows removed per rule,
invoices in the split, output files). The LLM adds only a short comment in words.

<img src="docs/screenshots/05_agents_running.png" alt="Agents running" width="100%">

**③ The outlier decision.** Outlier Detection runs in two phases. In *detect*, it flags abnormally large baskets and
changes nothing. The main agent then asks you. The numbers in that question are **inserted by code** from the detection
result, and "yes" always means "remove". In *apply*, it carries out your decision.

<img src="docs/screenshots/06_outlier_question.png" alt="Outlier removal question" width="100%">

**④ Final answer.** When the Evaluation agent finishes, the main agent writes a short summary. The results table and all
numbers are attached by code. Follow-up buttons let you change parameters in plain language (*"Lower the minimum support
to 0.5% and run only the last two agents again."*). Earlier outputs stay in the workspace, so only the agents that are
needed run again.

<img src="docs/screenshots/07_workflow_finished.png" alt="Workflow finished" width="100%">

**⑤ Observability.** The tabs under the chat show totals per agent, every tool call, every LLM call (latency, input and
output tokens, the next action the model chose) and every error or rate-limit wait. You can open the full message
history of any LLM call.

<img src="docs/screenshots/08_llm_call_log.png" alt="LLM call log" width="100%">

### Screen 3: Results & Analysis

**Comparison.** The three algorithms side by side: runtime (median of the timed runs), peak memory, itemsets and rules,
rule quality (support / confidence / lift) and hold-out metrics. The header confirms that the three outputs are
**identical** (Jaccard = 1 for every pair), which is a built-in correctness check.

<img src="docs/screenshots/09_results_comparison.png" alt="Results comparison" width="100%">

**Rules and itemsets.** An interactive rule explorer with lift / confidence sliders and product search, plus a
support × confidence × lift scatter plot. The strongest rules are product families bought together, such as
*REGENCY SUGAR BOWL GREEN → REGENCY MILK JUG PINK* (confidence 0.79, **lift 59**: 59 times more likely than by chance).

<img src="docs/screenshots/10_rules_explorer.png" alt="Rules explorer" width="100%">

**Performance experiments.** Reproducible benchmarks produced by `experiments/run_experiments.py`: the effect of minimum
support, scalability with dataset size, tool time per agent, the effect of outlier removal and significance tests.

<img src="docs/screenshots/11_experiments_minsup_size.png" alt="Performance experiments" width="100%">

<details>
<summary><b>More: outlier effect, significance tests, LLM usage</b></summary>

<img src="docs/screenshots/12_experiments_outliers_significance.png" alt="Outlier effect and significance tests" width="100%">

<img src="docs/screenshots/13_llm_usage.png" alt="LLM usage" width="100%">

</details>

The **Export** tab downloads `evaluation.json`, `comparison.csv`, the rule tables and PNG charts, separately or as one zip.

---

## Architecture

<img src="docs/figures/architecture.png" alt="Architecture diagram" width="100%">

Three design decisions shape the system:

1. **Agents pass file names, not data.** Each task agent reads the file written by the previous agent and writes its
   own (`workspace/01_…` → `06_…`). The LLM receives only counts, summaries and small samples, never the 540K rows.
   This keeps prompts small enough for a free tier (~8K tokens/min) and makes every step reproducible.
2. **The orchestrator has only two tools.** `start_task_agent(agent_name, instruction)` creates a **new** agent for every
   start, so a task agent has no memory of earlier runs. `ask_user(question, approval_key)` blocks until you answer.
   One lock prevents two task agents from running at the same time.
3. **Each later stage is invalidated.** When a tool runs, it deletes the outputs of all later stages
   (`core/workspace.invalidate_after`). The files on disk therefore always come from one consistent run, and a missing
   file tells you which agent still has to run.

A typical session:

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant M as Main agent<br/>(gpt-oss-120b)
    participant T as Task agent<br/>(gpt-oss-20b)
    participant W as Workspace<br/>(files on disk)

    U->>M: "Mine rules with min support 1%, remove abnormal baskets"
    M->>U: ask_user(plan, approval_key="plan")
    U-->>M: ✅ Approve
    loop agents 1 → 6, one at a time
        M->>T: start_task_agent(name, instruction with approved parameters)
        T->>W: tool reads previous file, writes its own
        W-->>T: compact JSON summary
        T-->>M: report = numbers from the tool + one comment from the LLM
        Note over M: Agent 4 detects → M asks the user → Agent 4 applies
    end
    M-->>U: short summary + results table written by code
```

---

## The data pipeline, agent by agent

Each agent is a thin LLM wrapper around **plain Python functions** in [`tools/`](tools/). The functions can be tested
on their own and run without an LLM.

| # | Agent | Tool(s) | What it does | Output |
|---|---|---|---|---|
| 1 | **Data Transformation** | `load_and_transform`, `preview_table` | Normalises column names, types and text. Fills a missing description from the most common description of the same stock code, marks missing customers as `UNKNOWN`, and adds `is_cancelled`, `is_adjustment`, `line_total` and `invoice_month`. The first Excel read (~15 s) is cached as Parquet. | `01_transformed.parquet` |
| 2 | **Data Filtering** | `filter_records` | Removes cancelled invoices (`C…`), bad-debt adjustments (`A…`), rows with quantity ≤ 0 or price ≤ 0, rows with no description, non-product codes (postage, fees, discounts; a product code matches `^\d{5}[A-Z]{0,2}$`) and duplicates. Can keep only one country or sample a fraction of invoices. Holds out 20% of the **invoices** as a test set. | `02_train.parquet`, `02_test.parquet` |
| 3 | **Feature Extraction** | `build_baskets` | One basket per invoice: the set of distinct stock codes in it. Also builds an item catalogue with each product's training support. | `03_baskets.json`, `03_items.csv` |
| 4 | **Outlier Detection** | `detect_outliers` → *ask user* → `apply_outlier_decision` | Flags abnormally large baskets (wholesale orders) by size with the IQR rule or a log z-score. The threshold is learned on the training data and applied to both splits. Data is removed **only after you approve**. | `04_outliers.json`, `04_baskets_clean.json` |
| 5 | **Algorithm Execution** | `run_algorithms` | Encodes the baskets as integer ids, runs Apriori, Eclat and FP-Growth on **the same input with the same `min_count`**, each in its own subprocess, times them over several runs (reporting the median), measures peak memory and generates rules. | `05_mining/{algo}_itemsets.parquet`, `{algo}_rules.parquet`, `summary.json` |
| 6 | **Evaluation** | `evaluate_results` | Compares the algorithms on output size, rule quality, agreement, hold-out confidence and lift, hit-rate@5, runtime, memory and runtime significance. | `06_evaluation.json` |

What the live run did to the data:

```
541,909 raw rows
  − 9,288 cancelled · − 3 adjustments · − 1,336 quantity ≤ 0 · − 1,179 price ≤ 0
  − 2,378 non-product codes · − 5,221 duplicates
= 522,504 rows → 19,773 invoices → 15,818 training + 3,955 hold-out baskets
  − 561 + 111 outlier baskets (> 95 distinct items; 3.55% of baskets but 28.2% of all item occurrences)
= 15,257 training baskets · 3,844 hold-out baskets · 3,629 distinct items
```

---

## Algorithms

All three miners live in [`algorithms/`](algorithms/) and share one signature:

```python
algorithm(transactions: list[list[int]], min_count: int, max_len: int | None) -> dict[tuple[int, ...], int]
```

They are **exact** algorithms: on the same input they must return exactly the same frequent itemsets and support counts.
They differ in data layout, search strategy, speed and memory, which is what this project measures.
[`tests/test_algorithms.py`](tests/test_algorithms.py) checks all three against `mlxtend` and against each other.

`min_count` is derived once in [`tools/mining.py`](tools/mining.py) as `ceil(min_support × N)`, with a small tolerance
for floating-point noise (`0.07 × 100` must give 7, not 8). All three algorithms therefore use exactly the same threshold.

### 1. Apriori (baseline)

*Agrawal & Srikant, 1994* · [`algorithms/apriori.py`](algorithms/apriori.py)

**Idea:** a breadth-first, level-wise search over the *horizontal* layout (transaction → items). It relies on the
**Apriori property**: every subset of a frequent itemset is frequent, so a candidate with an infrequent subset is pruned
before it is counted.

```
L1 = frequent single items
for k = 2, 3, ...:
    JOIN   two frequent (k-1)-itemsets that share their first k-2 items  → candidate
    PRUNE  drop the candidate if any (k-1)-subset is not in L(k-1)
    COUNT  one scan over all transactions
    Lk  =  candidates with count ≥ min_count
stop when Lk is empty
```

**Implementation details:**
- Candidates are grouped by their `(k-1)`-prefix, so the join step pairs only the last items within a group.
- Infrequent items are removed from each transaction at the start. After each level, **transaction trimming** removes
  items that appear in no frequent k-itemset, and transactions shorter than k+1.
- **Adaptive counting:** for a short transaction, the algorithm enumerates its k-subsets and looks them up in the
  candidate dictionary. For a long one, it tests every candidate against the transaction's set. The choice is made per
  transaction by comparing `C(len(t), k)` with the number of candidates.

**Cost:** one database scan per level. The number of candidates can grow combinatorially (|L1|·(|L1|−1)/2 at k=2),
so Apriori slows down sharply at low support: **1.40 s at 0.5% support**, against 0.29 s for Eclat.

### 2. Eclat (alternative)

*Zaki, 2000* · [`algorithms/eclat.py`](algorithms/eclat.py)

**Idea:** a depth-first search over the *vertical* layout (item → set of transaction ids). The support of an extension
is the size of an intersection:

```
support(X ∪ {y}) = | tidset(X) ∩ tidset(y) |
```

After the vertical layout is built, the database is never scanned again.

**Implementation details:**
- Each tid-set is a single **Python `int` used as a bitset** (bit *i* = transaction *i* contains the item).
  Intersection is `a & b` and support is `x.bit_count()`. Both run in C over machine words, so one intersection
  processes 64 transactions per word operation.
- Items are processed in **ascending support order**, which keeps the equivalence classes (itemsets that share a
  prefix) small.
- Recursion goes over equivalence classes. Only the bitsets on the current DFS path are kept in memory.

**Cost:** time is dominated by the intersections (≈ |candidates| × N/64 word operations), and memory holds the bitsets
of one DFS path. On this data it is the **fastest** of the three at every support level and the **leanest** from 1.5% support down (0.10 s and 4.7 MB at 1%).

### 3. FP-Growth (advanced)

*Han, Pei & Yin, 2000* · [`algorithms/fpgrowth.py`](algorithms/fpgrowth.py)

**Idea:** pattern growth **without candidate generation**. The database is compressed into a prefix tree, the FP-tree,
which is then mined recursively.

```
1. scan 1: count items, keep the frequent ones, order them by descending frequency
2. scan 2: insert every transaction (frequent items, in that order) into the FP-tree;
           transactions with a common prefix share nodes; a header table links all nodes of an item
3. for each item a (least frequent first):
       support(suffix ∪ {a}) = sum of the counts of a's nodes
       conditional pattern base = prefix paths of a's nodes, weighted by node count
       build a conditional FP-tree from it and mine it recursively with suffix ∪ {a}
```

**Implementation details:**
- `_Node` uses `__slots__` (item, count, parent, children dict) to reduce the per-node overhead.
- The same `_build_tree` function builds the initial tree and every conditional tree from `(path, count)` pairs.
  Infrequent items are dropped and the items are re-ranked inside each conditional base.
- Prefix paths are collected by walking parent pointers from every node listed in the header table.

**Cost:** only two database scans. The work moves into building and walking many small conditional trees. In
pure Python, allocating those node objects costs more than Eclat's C-level bit operations, so FP-Growth uses
**the most memory** (64.6 MB at 1%). It still scales better than Apriori as support drops (0.62 s against 1.40 s at 0.5%).

### Association rules and their measures

[`algorithms/rules.py`](algorithms/rules.py) is shared by all three algorithms. For every frequent itemset *Z* and every
non-empty proper subset *X*, it builds the rule *X → Y* with *Y = Z \ X* and keeps it when
`confidence ≥ min_confidence`:

| Measure | Formula | Meaning |
|---|---|---|
| support | count(Z) / N | how common the whole pattern is |
| confidence | count(Z) / count(X) | P(Y \| X): how often Y is bought when X is |
| lift | confidence / support(Y) | > 1 means X and Y appear together more often than chance |
| leverage | support(Z) − support(X)·support(Y) | the co-occurrence above independence, as a fraction of baskets |
| conviction | (1 − support(Y)) / (1 − confidence) | how much more often X would appear without Y if X and Y were independent (∞ when confidence = 1) |

Rules are sorted by lift and then by confidence.

### Outlier detection (IQR / log z-score)

[`tools/outliers.py`](tools/outliers.py). In this web shop, the abnormal baskets are the **very large** ones: wholesale
customers buying hundreds of different products in one invoice. There are few of them, but they create a huge number
of item combinations, distort co-occurrence counts and slow mining down.

| Method | Rule | Notes |
|---|---|---|
| `iqr` (default) | size > Q3 + k·IQR | Tukey's fence; k = 3 marks "far out" values. On this data: 29 + 3·22 = **95 items** |
| `zscore_log` | log(size) > mean + k·std of log(size) | Basket sizes are right-skewed, so the z-score is computed on the log scale |

The threshold is learned **on the training baskets only** and then applied to both splits. This avoids leakage from the
test set. Removing the outliers makes **Apriori 4× faster** at 1% support (1.48 s → 0.36 s) and shrinks the result from
2,077 to 955 itemsets. Most of those extra itemsets came from a few wholesale orders.

### Evaluation methods

[`tools/evaluation.py`](tools/evaluation.py)

- **Agreement:** the Jaccard similarity of the itemset sets of every pair of algorithms, plus an exact set-equality flag.
  A rounded Jaccard of 0.99996 would display as 1.0, so equality is checked separately.
- **Hold-out rule quality:** every rule is re-measured on the unseen test baskets (bitset counting again), giving the
  mean test confidence, the mean absolute change in confidence and the share of rules whose lift stays > 1.
- **Hit-rate@5 (leave-one-out recommender):** for up to 3,000 test baskets with at least 2 items, hide one random item,
  apply the rules (by confidence, then lift) to the rest, and recommend 5 items. A hit means the hidden item is among
  them. *Coverage* is the share of baskets that got at least one recommendation.
- **Efficiency:** the median runtime over the repeated runs, and peak memory measured with `tracemalloc` in a separate
  run, since tracing slows Python down.
- **Significance:** a **Friedman test** across the three algorithms on repeated runs, then pairwise **Wilcoxon
  signed-rank** tests with **Holm** correction (in the experiments).
- **Fair measurement:** [`algorithms/measure.py`](algorithms/measure.py) runs each algorithm in a **fresh Python
  subprocess**, sending the job in and the result back with `pickle`. Inside the GUI process, Streamlit's refresh
  competes for the interpreter: Eclat measured 0.21 s there instead of 0.10 s.

---

## Results

Live run, min support 1%, min confidence 0.3, 15,257 training baskets, median of 3 runs on an Apple Silicon laptop:

| | Apriori | Eclat | FP-Growth |
|---|---:|---:|---:|
| **Runtime** | 0.362 s | **0.102 s** | 0.354 s |
| **Peak memory** | 21.0 MB | **4.7 MB** | 64.6 MB |
| Frequent itemsets (by length 1/2/3/4) | 955 (577/294/81/3) | 955 | 955 |
| Rules | 711 | 711 | 711 |

All three algorithms found the same itemsets and rules (Jaccard = 1.0). For the rules: **mean confidence 0.50,
median lift 10.9, maximum lift 59.1, and 100% of the rules have lift > 1**. On the hold-out baskets, mean confidence is
0.509 (the rules generalise: the mean absolute change is only 0.043), **hit-rate@5 is 11.0%** and coverage is 73.2%.

Effect of minimum support (from `exports/experiments/minsup.csv`):

| min support | itemsets | rules | Apriori | Eclat | FP-Growth | hit-rate@5 |
|---:|---:|---:|---:|---:|---:|---:|
| 3% | 89 | 2 | 0.053 s | 0.029 s | 0.086 s | 0.3% |
| 2% | 236 | 83 | 0.101 s | 0.063 s | 0.139 s | 4.4% |
| 1% | 955 | 711 | 0.355 s | 0.107 s | 0.341 s | 11.0% |
| 0.5% | 4,074 | 7,961 | 1.403 s | 0.293 s | 0.617 s | 17.0% |

<p>
<img src="exports/figures/runtime_vs_minsup.png" alt="Runtime vs minimum support" width="49%">
<img src="exports/figures/memory_vs_minsup.png" alt="Memory vs minimum support" width="49%">
</p>

**Takeaways**

- **Eclat wins on this data.** Bitset intersections run in C, which offsets Python's interpreter overhead, and the
  data is sparse (3.6K items, ~20 items per basket).
- **Apriori degrades fastest** as support drops, because its candidate generation grows combinatorially.
  It is 4.8× slower than Eclat at 0.5%.
- **FP-Growth beats Apriori at low support** but carries the highest memory cost, since a Python object per tree node
  is expensive.
- The runtime differences are **statistically significant** (Friedman χ² = 69.4, p ≈ 9·10⁻¹⁶, 45 blocks).
  Apriori vs. Eclat and Eclat vs. FP-Growth are significant after Holm correction. Apriori vs. FP-Growth is not (p = 0.17).
- Lower support gives better recommendations (hit-rate 0.3% → 17%) at the cost of many more rules. This is the main
  trade-off a user tunes through the agents.

---

## Keeping the LLM honest: guardrails in code

Small open models, and sometimes large ones, attach real numbers to the wrong label, change a parameter, leak their
reasoning or finish early. None of those failures is left to the prompt. The table below lists the rules that code
enforces, each one added after a failure seen in live sessions:

| Rule | Where |
|---|---|
| No task agent starts before you approve a plan. Only one runs at a time, and never before its input file exists. | [`agents/main_agent.py`](agents/main_agent.py) |
| Outliers are never removed without a clear yes. An unclear or mixed answer approves nothing and the question is asked again (English and Turkish, with negation handling: *"don't remove"* counts as no). | [`agents/task_agents.py`](agents/task_agents.py), [`agents/user_channel.py`](agents/user_channel.py) |
| The numbers in the outlier question come from the tool, and "yes" always means "remove". A question phrased the other way round (*"Shall I keep them?"*) is replaced by the removal question. | [`agents/outlier_question.py`](agents/outlier_question.py) |
| Tools run only with the parameter values you approved. A changed value (e.g. `test_fraction=0.5` instead of `0.2`) is refused, and the error names the approved value. | [`agents/plan_check.py`](agents/plan_check.py) |
| The main agent cannot finish before every agent in the workflow has run. Skipped agents are listed in the answer. | [`agents/workflow_check.py`](agents/workflow_check.py) |
| The numbers in task-agent reports are written from tool results. Sentences of the LLM that contain numbers are dropped. | [`agents/task_reports.py`](agents/task_reports.py) |
| The results in the final answer are written from tool results. | [`agents/final_results.py`](agents/final_results.py) |
| The LLM cannot call an algorithm the fastest, slowest or leanest unless the measurements say so. | [`agents/claim_check.py`](agents/claim_check.py) |
| Any other number in an answer must appear in a tool result (rounding and percentages are accepted). Otherwise the answer is rejected once and then flagged. | [`agents/number_check.py`](agents/number_check.py) |
| Broken tool calls from small models (wrong schema, gpt-oss "harmony" leaks, plain-text final answers) are repaired or retried. Rate limits are retried after the wait the provider asks for, and the wait is shown in the GUI. | [`core/llm.py`](core/llm.py) |
| The dataset is never sent to the LLM. Tools return only counts, summaries and samples of at most 10 rows. | [`tools/`](tools/) |

---

## Testing

```bash
python -m pytest -q        # 430 passed in ~10 s
```

- [`tests/fake_llm.py`](tests/fake_llm.py) replaces `LiteLLMModel.generate` with a scripted model. **Everything else is
  real**: the agents, tools, approvals, checks, event log and GUI, which is tested through Streamlit's `AppTest`.
- `test_algorithms.py` checks the three miners against a textbook example, a brute-force count on random data and
  `mlxtend`, plus `max_len`, the rule measures and the subprocess measurement.
- `test_workflow_e2e.py` runs the full dialogue (plan, outlier question, follow-up) through the CLI and the GUI.
- `test_live_findings.py`, `test_task_reports.py`, `test_final_results.py` and `test_fixes.py` turn failures seen in
  live sessions and code reviews into regression tests, often with the model's real answers.

---

## Configuration

All defaults live in **[`core/config.py`](core/config.py)**. The tools, the agents' tool signatures and the main
agent's prompt read them from there, so they always agree.

| Parameter | Default | |
|---|---|---|
| `min_support` | 0.01 | fraction of training baskets |
| `min_confidence` | 0.3 | |
| `max_len` | none | maximum itemset length |
| `test_fraction` | 0.2 | hold-out invoices |
| `sample_fraction` | 1.0 | use 0.1 / 0.5 for scalability runs |
| `outlier_method`, `outlier_k` | `iqr`, 3.0 | |
| `repeats` | 3 | timed runs per algorithm (≥ 5 also gives a Friedman test) |

Environment variables (`.env`, see [`.env.example`](.env.example)):

```bash
GROQ_API_KEY=gsk_...
MAIN_MODEL=groq/openai/gpt-oss-120b      # any LiteLLM model id, e.g. anthropic/claude-haiku-5-5
TASK_MODEL=groq/openai/gpt-oss-20b
REASONING_EFFORT=low
DISABLED_AGENTS=outlier_detection        # switch task agents off (comma separated)
```

You can also change parameters at run time in plain language, e.g. *"Run the whole workflow on a 10% sample of the
invoices and keep the outliers"* or *"Run the last two agents again with minimum confidence 0.5."*

---

## Project structure

```
├── agents/                 the agent layer
│   ├── main_agent.py       orchestrator: start_task_agent, ask_user, session handling
│   ├── task_agents.py      the six task agents and their tool wrappers
│   ├── prompts.py          system prompts (kept short for free-tier token limits)
│   ├── user_channel.py     terminal / GUI / scripted channels + yes/no/unclear parser
│   └── *_check.py, task_reports.py, final_results.py, outlier_question.py   ← guardrails
├── tools/                  the data operations, one file per task agent (plain Python, no LLM)
├── algorithms/             apriori.py · eclat.py · fpgrowth.py · rules.py · measure.py
├── core/                   config.py · workspace.py · events.py (run log) · llm.py (LLM wrapper)
├── gui/                    Streamlit app: app.py + one module per screen, charts, styling
├── experiments/            run_experiments.py → exports/experiments/*.csv, exports/figures/*.png
├── scripts/                download_data.py
├── tests/                  430 tests, including a scripted fake LLM for end-to-end runs
├── docs/                   architecture diagram, screenshots, example_session/ (log of a live run)
├── main.py                 command-line version
└── requirements.txt
```

At run time the app also creates `data/` (dataset and Parquet cache), `workspace/` (files shared by the agents) and
`logs/<session>/` (`events.jsonl` and `llm_calls.jsonl`). All three are ignored by git.

---

## Tech stack

| Layer | Tools |
|---|---|
| Agents | [smolagents](https://github.com/huggingface/smolagents) 1.26 (`ToolCallingAgent`, final-answer checks, step callbacks) |
| LLM access | [LiteLLM](https://github.com/BerriAI/litellm); default [Groq](https://groq.com) `openai/gpt-oss-120b` (main) and `openai/gpt-oss-20b` (tasks) |
| Data | pandas 3, NumPy, PyArrow (Parquet), openpyxl |
| Statistics | SciPy (Friedman, Wilcoxon) |
| GUI and charts | Streamlit 1.67 (live fragments, background agent thread), Altair, Matplotlib |
| Testing | pytest, Streamlit `AppTest`, mlxtend (reference implementation) |

**Dataset:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). Daqing Chen, Sai Liang Sain
and Kun Guo (2012), *Data mining for the online retail industry*. CC BY 4.0.

---

## Authors

This project was designed and built by:

<table>
  <tr>
    <td align="center" width="200">
      <a href="https://github.com/VeliBasarSahinli">
        <img src="https://github.com/VeliBasarSahinli.png?size=200" width="100" alt="Veli Başar Şahinli"><br>
        <b>Veli Başar Şahinli</b>
      </a><br>
      <sub><a href="https://github.com/VeliBasarSahinli">@VeliBasarSahinli</a></sub>
    </td>
    <td align="center" width="200">
      <a href="https://github.com/Recepkrky">
        <img src="https://github.com/Recepkrky.png?size=200" width="100" alt="Recep Karakaya"><br>
        <b>Recep Karakaya</b>
      </a><br>
      <sub><a href="https://github.com/Recepkrky">@Recepkrky</a></sub>
    </td>
  </tr>
</table>

---

## License

Released under the [MIT License](LICENSE). © 2026 Veli Başar Şahinli, Recep Karakaya.
