"""Download the UCI Online Retail dataset into data/raw/online_retail.xlsx.

Usage:  python scripts/download_data.py
Source: https://archive.ics.uci.edu/dataset/352/online+retail
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "data" / "raw" / "online_retail.xlsx"


def main() -> int:
    if TARGET.exists():
        print(f"Already downloaded: {TARGET}")
        return 0

    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        payload = resp.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        xlsx = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        if len(xlsx) != 1:
            print(f"Expected one .xlsx in the archive, found: {zf.namelist()}", file=sys.stderr)
            return 1
        data = zf.read(xlsx[0])  # read the single member by name; never extract arbitrary paths

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print(f"Saved {len(data) / 1e6:.1f} MB to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
