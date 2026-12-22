"""The shared workspace: every task agent reads its input from and writes its output to
files here. Data never travels inside agent messages — only paths and summary numbers.

    01_transformed.parquet      Agent 1  clean, uniform table
    02_train.parquet            Agent 2  filtered rows of the training invoices
    02_test.parquet             Agent 2  filtered rows of the hold-out invoices
    03_baskets.json             Agent 3  one basket (list of items) per invoice, train + test
    03_items.csv                Agent 3  item catalogue (stock code, description, frequency)
    04_outliers.json            Agent 4  detected outlier baskets (detect phase)
    04_baskets_clean.json       Agent 4  baskets after the user's decision (apply phase)
    05_mining/                  Agent 5  itemsets + rules of each algorithm, summary.json
    06_evaluation.json          Agent 6  comparison of the three algorithms
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .config import WORKSPACE

_dir: Path = WORKSPACE      # the experiments script points this to a separate folder


def use(directory: Path) -> None:
    """Use another workspace folder (experiments must not overwrite the GUI's results)."""
    global _dir
    _dir = Path(directory)


def root() -> Path:
    return _dir


FILES = {
    1: ["01_transformed.parquet"],
    2: ["02_train.parquet", "02_test.parquet"],
    3: ["03_baskets.json", "03_items.csv"],
    4: ["04_outliers.json", "04_baskets_clean.json"],
    5: ["05_mining"],
    6: ["06_evaluation.json"],
}


def path(name: str) -> Path:
    _dir.mkdir(parents=True, exist_ok=True)
    return _dir / name


def invalidate_after(stage: int) -> None:
    """A new output of `stage` makes the outputs of all later stages stale: delete them."""
    for s, names in FILES.items():
        if s > stage:
            for name in names:
                p = _dir / name
                if p.is_dir():
                    shutil.rmtree(p)
                elif p.exists():
                    p.unlink()


def write_json(name: str, obj) -> Path:
    p = path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def read_json(name: str):
    p = _dir / name
    if not p.exists():
        raise FileNotFoundError(f"{name} not found in the workspace: run the earlier task agent first.")
    return json.loads(p.read_text())


def require(name: str) -> Path:
    p = _dir / name
    if not p.exists():
        raise FileNotFoundError(f"{name} not found in the workspace: run the earlier task agent first.")
    return p


def current_baskets_file() -> str:
    """Agent 5 mines the cleaned baskets if outlier treatment ran, else Agent 3's baskets."""
    return "04_baskets_clean.json" if (_dir / "04_baskets_clean.json").exists() else "03_baskets.json"


def status() -> dict[str, bool]:
    return {name: (_dir / name).exists() for names in FILES.values() for name in names}
