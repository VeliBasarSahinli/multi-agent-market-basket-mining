"""Agent 1 – Data Transformation: raw Excel file -> clean, uniform table.

Output: workspace/01_transformed.parquet
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from core import workspace
from core.config import CACHE_DIR, RAW_DATA

COLUMN_NAMES = {
    "InvoiceNo": "invoice_no", "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoice_date", "UnitPrice": "unit_price",
    "CustomerID": "customer_id", "Country": "country",
}


def load_raw(raw_path: Path = RAW_DATA) -> pd.DataFrame:
    """Read the raw Excel file. The first read (~15 s) is cached as parquet in data/cache/."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found. Run: python scripts/download_data.py")
    cache = CACHE_DIR / (raw_path.stem + ".parquet")
    if cache.exists() and cache.stat().st_mtime >= raw_path.stat().st_mtime:
        return pd.read_parquet(cache)
    df = pd.read_excel(raw_path, dtype={"InvoiceNo": str, "StockCode": str})
    # one Description cell is a number in the Excel file: store the column as text
    df["Description"] = df["Description"].map(lambda x: x if pd.isna(x) else str(x))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def transform_data(raw_path: str | None = None) -> dict:
    raw = load_raw(Path(raw_path) if raw_path else RAW_DATA)
    before = {"records": len(raw), "features": raw.shape[1]}
    missing_before = {COLUMN_NAMES.get(c, c): int(n) for c, n in raw.isna().sum().items() if n}

    df = raw.rename(columns=COLUMN_NAMES)

    # --- types and formats ---
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip().str.upper()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    desc = df["description"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
    normalised = int(((desc != df["description"].astype("string")) & desc.notna()).sum())
    df["description"] = desc.replace("", pd.NA)
    df["quantity"] = df["quantity"].astype("int64")
    df["unit_price"] = df["unit_price"].astype("float64")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64").astype("string")
    df["country"] = df["country"].astype("string").str.strip()

    # --- missing values ---
    # a missing description is filled with the most common description of the same stock code
    missing_desc = df["description"].isna()
    common = (df.loc[~missing_desc].groupby("stock_code")["description"]
              .agg(lambda s: s.value_counts().index[0]))
    df.loc[missing_desc, "description"] = df.loc[missing_desc, "stock_code"].map(common)
    filled = int(missing_desc.sum() - df["description"].isna().sum())
    # customer id is not needed for market-basket analysis: keep the rows, mark as UNKNOWN
    missing_customer = int(df["customer_id"].isna().sum())
    df["customer_id"] = df["customer_id"].fillna("UNKNOWN")

    # --- derived features ---
    df["is_cancelled"] = df["invoice_no"].str.startswith("C")
    df["is_adjustment"] = df["invoice_no"].str.startswith("A")
    df["line_total"] = df["quantity"] * df["unit_price"]
    df["invoice_month"] = df["invoice_date"].dt.strftime("%Y-%m")

    workspace.invalidate_after(1)
    out = workspace.path("01_transformed.parquet")
    df.to_parquet(out, index=False)

    return {
        "output_file": out.name,
        "before": before,
        "after": {"records": len(df), "features": df.shape[1]},
        "missing_values_before": missing_before,
        "missing_description_filled_from_same_stock_code": filled,
        "missing_description_left": int(df["description"].isna().sum()),
        "missing_customer_id_marked_unknown": missing_customer,
        "descriptions_normalised": normalised,
        "new_features": ["is_cancelled", "is_adjustment", "line_total", "invoice_month"],
        "date_range": [str(df["invoice_date"].min().date()), str(df["invoice_date"].max().date())],
    }


def preview(file_name: str, n_rows: int = 5) -> dict:
    """Small sample + column types of a workspace table (never the whole table)."""
    n_rows = max(1, min(int(n_rows), 10))
    p = workspace.require(file_name)
    df = pd.read_parquet(p)
    return {"file": file_name, "shape": list(df.shape),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "sample": df.head(n_rows).astype(str).to_dict(orient="records")}
