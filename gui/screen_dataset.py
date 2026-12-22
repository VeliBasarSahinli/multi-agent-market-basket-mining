"""Screen 1 – Dataset Manager: statistics, distributions, filtering and exploration of data samples."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import workspace
from core.config import RAW_DATA, WORKSPACE
from gui import style
from gui.charts import single_bar

SOURCES = {
    "Raw dataset (UCI Online Retail)": None,
    "Transformed table (Agent 1)": "01_transformed.parquet",
    "Filtered training data (Agent 2)": "02_train.parquet",
}
BASKET_BINS = ["1", "2-5", "6-10", "11-20", "21-50", "51-100", "101-200", ">200"]


@st.cache_data(show_spinner="Loading data ...")
def _load(source_file: str | None, mtime: float) -> pd.DataFrame:
    if source_file is None:
        from tools.transformation import load_raw
        df = load_raw(RAW_DATA)
        return df.rename(columns={"InvoiceNo": "invoice_no", "StockCode": "stock_code", "Description": "description",
                                  "Quantity": "quantity", "InvoiceDate": "invoice_date", "UnitPrice": "unit_price",
                                  "CustomerID": "customer_id", "Country": "country"})
    return pd.read_parquet(WORKSPACE / source_file)


def render() -> None:
    style.page_title("Dataset Manager", "UCI Online Retail: invoices of a UK-based online shop, 01/12/2010 – 09/12/2011")
    available = {k: v for k, v in SOURCES.items() if v is None or (WORKSPACE / v).exists()}
    label = st.selectbox("Data source", list(available), help="Agent outputs appear here after the workflow ran.")
    source = available[label]
    if source is None and not RAW_DATA.exists():
        st.error("Raw dataset not found. Run `python scripts/download_data.py` first.")
        return
    mtime = (WORKSPACE / source).stat().st_mtime if source else RAW_DATA.stat().st_mtime
    df = _load(source, mtime)

    c = st.columns(6)
    c[0].metric("Records", f"{len(df):,}")
    c[1].metric("Features", df.shape[1])
    c[2].metric("Invoices", f"{df['invoice_no'].nunique():,}")
    c[3].metric("Products", f"{df['stock_code'].nunique():,}")
    c[4].metric("Customers", f"{df['customer_id'].nunique():,}")
    c[5].metric("Countries", df["country"].nunique())
    st.caption("Source: https://archive.ics.uci.edu/dataset/352/online+retail")

    t1, t2, t3, t4 = st.tabs(["Distributions", "Features", "Filter and explore samples", "Items and files"])
    with t1:
        _distributions(df)
    with t2:
        info = pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum(),
                             "missing %": (df.isna().mean() * 100).round(2), "distinct": df.nunique()})
        st.dataframe(info, width="stretch")
        st.markdown("**Summary of the numeric features**")
        st.dataframe(df[["quantity", "unit_price"]].describe().T.round(2), width="stretch")
    with t3:
        _explore(df)
    with t4:
        _items_and_files()


def _distributions(df: pd.DataFrame) -> None:
    left, right = st.columns(2, gap="large")
    counts = df["country"].value_counts()
    top_country, top_rows = counts.index[0], int(counts.iloc[0])
    # the UK has ~91 % of the rows: it is shown as a number so the other countries stay readable
    others = counts.iloc[1:13].rename_axis("country").reset_index(name="rows")
    left.altair_chart(single_bar(others, "country", "rows", f"Rows per country (top 12 after {top_country})"),
                      width="stretch")
    left.caption(f"{top_country}: {top_rows:,} rows ({top_rows / len(df):.1%} of all rows) — not drawn, "
                 "it would hide the other countries.")
    top_items = (df.groupby("description")["invoice_no"].nunique().sort_values(ascending=False).head(12)
                 .rename_axis("product").reset_index(name="invoices"))
    right.altair_chart(single_bar(top_items, "product", "invoices", "Most frequent products (invoices)"),
                       width="stretch")

    left, right = st.columns(2, gap="large")
    months = (df.assign(month=pd.to_datetime(df["invoice_date"]).dt.strftime("%Y-%m"))
              .groupby("month")["invoice_no"].nunique().rename("invoices").reset_index())
    left.altair_chart(single_bar(months, "month", "invoices", "Invoices per month", horizontal=False),
                      width="stretch")
    sizes = df.groupby("invoice_no")["stock_code"].nunique()
    bins = pd.cut(sizes, [0, 1, 5, 10, 20, 50, 100, 200, 10_000], labels=BASKET_BINS)
    hist = bins.value_counts().sort_index().rename_axis("items per invoice").reset_index(name="invoices")
    right.altair_chart(single_bar(hist, "items per invoice", "invoices", "Basket size (distinct items per invoice)",
                                  horizontal=False, order=BASKET_BINS), width="stretch")
    right.caption(f"Basket size: mean {sizes.mean():.1f}, median {sizes.median():.0f}, max {sizes.max():,} items.")


def _explore(df: pd.DataFrame) -> None:
    f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
    sel_countries = f1.multiselect("Country", sorted(df["country"].dropna().unique()))
    text = f2.text_input("Description contains", "")
    code = f3.text_input("Stock code / invoice starts with", "")
    n = f4.number_input("Rows", 10, 2000, 200, step=50)
    view = df
    if sel_countries:
        view = view[view["country"].isin(sel_countries)]
    if text:
        view = view[view["description"].astype(str).str.contains(text, case=False, na=False, regex=False)]
    if code:
        view = view[view["stock_code"].astype(str).str.startswith(code.upper())
                    | view["invoice_no"].astype(str).str.startswith(code.upper())]
    st.write(f"{len(view):,} matching records ({view['invoice_no'].nunique():,} invoices)")
    st.dataframe(view.head(int(n)), width="stretch", height=420, hide_index=True)


def _items_and_files() -> None:
    if (WORKSPACE / "03_items.csv").exists():
        st.markdown("**Item catalogue (Agent 3)**")
        items = pd.read_csv(WORKSPACE / "03_items.csv")
        q = st.text_input("Search items", "")
        if q:
            items = items[items["description"].astype(str).str.contains(q, case=False, na=False, regex=False)]
        st.dataframe(items.head(500), width="stretch", height=320, hide_index=True)
    st.markdown("**Workspace files**")
    files = workspace.status()
    st.dataframe(pd.DataFrame([{"file": f, "written": "yes" if ok else "not yet"} for f, ok in files.items()]),
                 hide_index=True, width="stretch")
