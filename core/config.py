"""Project-wide settings. Change values here (or in .env) — nothing else is hard-coded."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ---- paths -------------------------------------------------------------------
RAW_DATA = ROOT / "data" / "raw" / "online_retail.xlsx"
CACHE_DIR = ROOT / "data" / "cache"          # parquet copy of the raw Excel file (fast reload)
WORKSPACE = ROOT / "workspace"               # shared files written by the task agents
LOGS = ROOT / "logs"                          # one folder per session: events + every LLM call
EXPORTS = ROOT / "exports"                    # tables / figures of the performance experiments

# ---- language models (any LiteLLM model id works, e.g. "anthropic/claude-haiku-5-5") ----
MAIN_MODEL = os.getenv("MAIN_MODEL", "groq/openai/gpt-oss-120b")   # main agent (orchestrator)
TASK_MODEL = os.getenv("TASK_MODEL", "groq/openai/gpt-oss-20b")    # the six task agents
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")           # fewer hidden reasoning tokens
LLM_MAX_RETRIES = 8                                                # retries after a rate-limit error
LLM_MAX_WAIT = 120                                                 # longer waits (daily limit): stop and tell the user
LLM_MAX_BROKEN_CALLS = 3                                           # retries after a malformed or empty answer

MAIN_AGENT_MAX_STEPS = 30
TASK_AGENT_MAX_STEPS = 5

# ---- task agents ---------------------------------------------------------------
# Order of the workflow. To switch an agent off, add its name to DISABLED_AGENTS in .env,
# e.g.  DISABLED_AGENTS=outlier_detection
TASK_AGENT_ORDER = [
    "data_transformation",
    "data_filtering",
    "feature_extraction",
    "outlier_detection",
    "algorithm_execution",
    "evaluation",
]
DISABLED_AGENTS = {a.strip() for a in os.getenv("DISABLED_AGENTS", "").split(",") if a.strip()}

# ---- default parameters of the data-science workflow ------------------------------
# The ONLY place for defaults: the tools, the agents' tools and the main agent's prompt all read them from here.
# After a change, restart the application (Ctrl+C, then streamlit run gui/app.py again).
DEFAULTS = {
    "min_support": 0.01,        # 1 % of the training baskets
    "min_confidence": 0.3,
    "max_len": None,            # no limit on itemset length
    "test_fraction": 0.2,       # hold-out baskets for evaluation
    "sample_fraction": 1.0,     # use 0.1 / 0.5 for scalability runs
    "seed": 42,
    "min_basket_size": 1,       # 1 = keep every basket
    "outlier_method": "iqr",    # "iqr" or "zscore_log"
    "outlier_k": 3.0,           # threshold multiplier for basket-size outliers
    "algorithms": ["apriori", "eclat", "fpgrowth"],
    "repeats": 3,               # timed runs per algorithm (the median is reported; >= 5 also gives a Friedman test)
    "top_k": 3,                 # top rules per algorithm in the Evaluation agent's report
}
