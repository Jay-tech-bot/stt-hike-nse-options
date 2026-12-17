"""Folder layout, manifest and loaders.

data/
  raw/<dataset>/<YYYY>/<original file name>     exactly what NSE / RBI served
  clean/<dataset>/<YYYY>/<dataset>_<YYYYMMDD>.csv.gz   one tidy file per trading day
  clean/series/*.csv                                  daily series (Nifty, VIX, T-bill)
  manifest.csv                                        one line per attempt: date, status, url, rows, sha256
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd

from .calendar import session_type

MANIFEST_FIELDS = ["dataset", "date", "status", "format", "url", "rows", "sha256", "note", "fetched_at"]


class Store:
    def __init__(self, root: str | Path = "data", fmt: str = "csv"):
        self.root = Path(root)
        self.fmt = fmt
        if fmt == "parquet":
            try:
                import pyarrow  # noqa: F401
            except ImportError as e:
                raise SystemExit("--format parquet needs pyarrow: pip install pyarrow") from e

    # paths
    def raw_path(self, dataset: str, d: dt.date, name: str) -> Path:
        return self.root / "raw" / dataset / str(d.year) / name

    def clean_path(self, dataset: str, d: dt.date) -> Path:
        ext = "parquet" if self.fmt == "parquet" else "csv.gz"
        return self.root / "clean" / dataset / str(d.year) / f"{dataset}_{d:%Y%m%d}.{ext}"

    def series_path(self, name: str) -> Path:
        return self.root / "clean" / "series" / f"{name}.csv"

    # io
    def save_raw(self, dataset: str, d: dt.date, name: str, content: bytes) -> str:
        p = self.raw_path(dataset, d, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    def save_clean(self, dataset: str, d: dt.date, df: pd.DataFrame) -> Path:
        p = self.clean_path(dataset, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.fmt == "parquet":
            df.to_parquet(p, index=False)
        else:
            df.to_csv(p, index=False, compression="gzip")
        return p

    def has_clean(self, dataset: str, d: dt.date) -> bool:
        return self.clean_path(dataset, d).exists()

    def log(self, **row) -> None:
        p = self.root / "manifest.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        row.setdefault("fetched_at", dt.datetime.now().isoformat(timespec="seconds"))
        with p.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})

    def manifest(self) -> pd.DataFrame:
        p = self.root / "manifest.csv"
        return pd.read_csv(p, dtype=str) if p.exists() else pd.DataFrame(columns=MANIFEST_FIELDS)


def load(dataset: str, start: str, end: str, root: str | Path = "data") -> pd.DataFrame:
    """Load the tidy daily files for a dataset ('fo', 'cm', 'indices') between two ISO dates."""
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    frames = []
    for p in sorted((Path(root) / "clean" / dataset).glob("*/*")):
        try:
            d = dt.datetime.strptime(p.name.split("_")[-1].split(".")[0], "%Y%m%d").date()
        except ValueError:
            continue
        if s <= d <= e:
            frames.append(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for c in ("trade_date", "expiry"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    if "trade_date" in df.columns:
        # flag special sessions (e.g. Diwali Muhurat trading); filter with session_type == "regular"
        df["session_type"] = df["trade_date"].dt.date.map(session_type)
    return df
