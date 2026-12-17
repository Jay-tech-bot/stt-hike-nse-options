"""NSE daily index snapshot (ind_close_all_DDMMYYYY.csv): Nifty 50, India VIX and every other index.

Fallback for India VIX only: NSE's historical VIX JSON endpoint, which needs browser cookies.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from .payload import col, norm_cols, num

HOSTS = ("https://nsearchives.nseindia.com", "https://archives.nseindia.com")
COLUMNS = ["trade_date", "index_name", "open", "high", "low", "close", "pct_change",
           "volume", "turnover_cr", "pe", "pb", "div_yield"]
DEFAULT_SERIES = {"nifty50": "NIFTY 50", "india_vix": "INDIA VIX", "nifty_bank": "NIFTY BANK"}
VIX_API = "https://www.nseindia.com/api/historicalOR/vixhistory"


def file_name(d: dt.date) -> str:
    return f"ind_close_all_{d:%d%m%Y}.csv"


def candidate_urls(d: dt.date) -> list[tuple[str, str]]:
    return [("snapshot", f"{h}/content/indices/{file_name(d)}") for h in HOSTS]


def parse(raw: pd.DataFrame) -> pd.DataFrame:
    df = norm_cols(raw)
    name = col(df, "Index Name")
    if name is None:
        raise ValueError(f"not an index snapshot, columns: {list(df.columns)[:8]}")
    date = col(df, "Index Date")
    out = pd.DataFrame({
        "trade_date": pd.to_datetime(date.str.title(), format="mixed", dayfirst=True, errors="coerce").dt.date,
        "index_name": name.str.upper().str.replace(r"\s+", " ", regex=True),
        "open": num(col(df, "Open Index Value")),
        "high": num(col(df, "High Index Value")),
        "low": num(col(df, "Low Index Value")),
        "close": num(col(df, "Closing Index Value")),
        "pct_change": num(col(df, "Change(%)")),
        "volume": num(col(df, "Volume")),
        "turnover_cr": num(col(df, "Turnover (Rs. Cr.)", "Turnover(Rs.Cr.)")),
        "pe": num(col(df, "P/E")),
        "pb": num(col(df, "P/B")),
        "div_yield": num(col(df, "Div Yield")),
    })
    return out[COLUMNS]


def sanity(df: pd.DataFrame, d: dt.date) -> list[str]:
    notes = []
    dates = set(df["trade_date"].dropna())
    if dates and dates != {d}:
        notes.append(f"file dated {sorted(dates)[:3]}, asked for {d}")
    for want in ("NIFTY 50", "INDIA VIX"):
        if want not in set(df["index_name"]):
            notes.append(f"{want} not in file")
    return notes


def parse_vix_api(payload: bytes) -> pd.DataFrame:
    """Parse the JSON from NSE's VIX history endpoint. Field names are matched loosely."""
    obj = json.loads(payload)
    rows = obj.get("data", obj) if isinstance(obj, dict) else obj
    recs = []
    for r in rows:
        keys = {k.upper(): k for k in r}

        def pick(*parts):
            for K, k in keys.items():
                if all(p in K for p in parts):
                    return r[k]
            return None

        recs.append({
            "trade_date": pick("TIMESTAMP") or pick("DATE"),
            "open": pick("OPEN"), "high": pick("HIGH"), "low": pick("LOW"),
            "close": pick("CLOSE"),
        })
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="mixed", dayfirst=True, errors="coerce").dt.date
    for c in ("open", "high", "low", "close"):
        df[c] = num(df[c].astype("string"))
    df["index_name"] = "INDIA VIX"
    return df.dropna(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)
