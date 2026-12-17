"""NSE F&O and cash-market bhavcopy: URLs, download and parsing for both file formats.

Formats
-------
legacy  : fo{DD}{MON}{YYYY}bhav.csv.zip / cm{DD}{MON}{YYYY}bhav.csv.zip, used up to 5 Jul 2024.
udiff   : BhavCopy_NSE_{FO|CM}_0_0_0_{YYYYMMDD}_F_0000.csv.zip, the common (UDiFF) bhavcopy,
          NSE's only CSV bhavcopy from 8 Jul 2024.

Both are mapped to one schema per segment so a panel can run across the switch.
Every column is read as text first, so a widened field (for example a longer volume
field) parses the same way as before.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .payload import as_int, col, norm_cols, num

UDIFF_START = dt.date(2024, 7, 8)
HOSTS = ("https://nsearchives.nseindia.com", "https://archives.nseindia.com")
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

FO_COLUMNS = [
    "trade_date", "instrument", "symbol", "expiry", "strike", "option_type",
    "open", "high", "low", "close", "last", "prev_close", "settle", "underlying",
    "volume", "contracts", "value_rs", "oi", "chg_oi", "trades", "lot_size", "src_format",
]
CM_COLUMNS = [
    "trade_date", "symbol", "series", "isin", "open", "high", "low", "close", "last",
    "prev_close", "volume", "value_rs", "trades", "src_format",
]
UDIFF_INSTR = {"IDF": "FUTIDX", "STF": "FUTSTK", "IDO": "OPTIDX", "STO": "OPTSTK"}


# ---------------------------------------------------------------- URLs
def legacy_name(seg: str, d: dt.date) -> str:
    return f"{seg}{d:%d}{MON[d.month - 1]}{d.year}bhav.csv.zip"


def udiff_name(seg: str, d: dt.date) -> str:
    return f"BhavCopy_NSE_{seg.upper()}_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def candidate_urls(seg: str, d: dt.date) -> list[tuple[str, str]]:
    """(format, url) pairs to try, the expected format for the date first."""
    seg = seg.lower()
    folder = "DERIVATIVES" if seg == "fo" else "EQUITIES"
    legacy = [("legacy", f"{h}/content/historical/{folder}/{d.year}/{MON[d.month-1]}/{legacy_name(seg, d)}")
              for h in HOSTS]
    udiff = [("udiff", f"{HOSTS[0]}/content/{seg}/{udiff_name(seg, d)}")]
    return udiff + legacy if d >= UDIFF_START else legacy + udiff


# ---------------------------------------------------------------- helpers
def _dates(s, fmts=("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y", "%d%b%Y")) -> pd.Series:
    if s is None:
        return None
    s = s.astype("string").str.strip().str.title()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for f in fmts:
        miss = out.isna()
        if not miss.any():
            break
        out[miss] = pd.to_datetime(s[miss], format=f, errors="coerce")
    return out.dt.date


def _quantity(contracts: pd.Series, lot: pd.Series) -> pd.Series:
    """contracts x lot size as exact Int64 (shares / index units); blank if the lot is
    missing or not positive, or if the product would not fit in 64 bits."""
    c = contracts.astype("Int64")
    lt = lot.astype("Int64")
    ok = c.notna() & lt.notna() & (lt > 0) & (c.abs() <= (np.iinfo(np.int64).max // lt.where(lt > 0, 1)))
    out = pd.Series(pd.NA, index=c.index, dtype="Int64")
    out[ok] = c[ok] * lt[ok]
    return out


def detect_format(df: pd.DataFrame) -> str:
    cols = {c.replace(" ", "").upper() for c in df.columns}
    if {"TRADDT", "TCKRSYMB"} <= cols:
        return "udiff"
    if "SYMBOL" in cols and ("INSTRUMENT" in cols or "SERIES" in cols):
        return "legacy"
    raise ValueError(f"unknown bhavcopy layout, columns: {list(df.columns)[:12]}")


# ---------------------------------------------------------------- F&O
def parse_fo(raw: pd.DataFrame) -> pd.DataFrame:
    df = norm_cols(raw)
    fmt = detect_format(df)
    out = pd.DataFrame(index=df.index)
    if fmt == "legacy":
        out["trade_date"] = _dates(col(df, "TIMESTAMP"))
        out["instrument"] = col(df, "INSTRUMENT")
        out["symbol"] = col(df, "SYMBOL")
        out["expiry"] = _dates(col(df, "EXPIRY_DT"))
        out["strike"] = num(col(df, "STRIKE_PR"))
        out["option_type"] = col(df, "OPTION_TYP")
        for k, c in [("open", "OPEN"), ("high", "HIGH"), ("low", "LOW"), ("close", "CLOSE"),
                     ("settle", "SETTLE_PR")]:
            out[k] = num(col(df, c))
        out["last"] = np.nan
        out["prev_close"] = np.nan
        out["underlying"] = np.nan
        out["contracts"] = as_int(col(df, "CONTRACTS"))
        out["volume"] = pd.array([pd.NA] * len(df), dtype="Int64")   # legacy file has no share volume
        out["value_rs"] = num(col(df, "VAL_INLAKH")) * 1e5
        out["oi"] = as_int(col(df, "OPEN_INT"))
        out["chg_oi"] = as_int(col(df, "CHG_IN_OI"))
        out["trades"] = pd.array([pd.NA] * len(df), dtype="Int64")
        out["lot_size"] = pd.array([pd.NA] * len(df), dtype="Int64")
    else:
        seg = col(df, "Sgmt")
        if seg is not None:
            df, out = df[seg.fillna("FO") == "FO"], out[seg.fillna("FO") == "FO"]
        out["trade_date"] = _dates(col(df, "TradDt"))
        tp = col(df, "FinInstrmTp")
        out["instrument"] = tp.map(lambda x: UDIFF_INSTR.get(x, x)) if tp is not None else pd.NA
        out["symbol"] = col(df, "TckrSymb")
        out["expiry"] = _dates(col(df, "XpryDt"))
        out["strike"] = num(col(df, "StrkPric"))
        out["option_type"] = col(df, "OptnTp")
        for k, c in [("open", "OpnPric"), ("high", "HghPric"), ("low", "LwPric"), ("close", "ClsPric"),
                     ("last", "LastPric"), ("prev_close", "PrvsClsgPric"), ("settle", "SttlmPric"),
                     ("underlying", "UndrlygPric")]:
            out[k] = num(col(df, c))
        # TtlTradgVol is the number of CONTRACTS, not quantity: on 2024-07-05 (both formats
        # published) it equals legacy CONTRACTS on 12,531 of 12,531 matched rows, and
        # TtlTradgVol / NewBrdLotQty matches none (`python -m sttdata crosscheck`).
        out["contracts"] = as_int(col(df, "TtlTradgVol"))
        out["lot_size"] = as_int(col(df, "NewBrdLotQty"))
        out["volume"] = _quantity(out["contracts"], out["lot_size"])
        out["value_rs"] = num(col(df, "TtlTrfVal"))
        out["oi"] = as_int(col(df, "OpnIntrst"))
        out["chg_oi"] = as_int(col(df, "ChngInOpnIntrst"))
        out["trades"] = as_int(col(df, "TtlNbOfTxsExctd"))
    out["option_type"] = out["option_type"].where(out["option_type"].isin(["CE", "PE"]))
    fut = out["instrument"].astype("string").str.startswith("FUT").fillna(False)
    out.loc[fut, "strike"] = np.nan
    out["src_format"] = fmt
    return out[FO_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------- cash market
def parse_cm(raw: pd.DataFrame) -> pd.DataFrame:
    df = norm_cols(raw)
    fmt = detect_format(df)
    out = pd.DataFrame(index=df.index)
    if fmt == "legacy":
        out["trade_date"] = _dates(col(df, "TIMESTAMP"))
        out["symbol"] = col(df, "SYMBOL")
        out["series"] = col(df, "SERIES")
        out["isin"] = col(df, "ISIN")
        for k, c in [("open", "OPEN"), ("high", "HIGH"), ("low", "LOW"), ("close", "CLOSE"),
                     ("last", "LAST"), ("prev_close", "PREVCLOSE")]:
            out[k] = num(col(df, c))
        out["volume"] = as_int(col(df, "TOTTRDQTY"))
        out["value_rs"] = num(col(df, "TOTTRDVAL"))
        out["trades"] = as_int(col(df, "TOTALTRADES"))
    else:
        out["trade_date"] = _dates(col(df, "TradDt"))
        out["symbol"] = col(df, "TckrSymb")
        out["series"] = col(df, "SctySrs")
        out["isin"] = col(df, "ISIN")
        for k, c in [("open", "OpnPric"), ("high", "HghPric"), ("low", "LwPric"), ("close", "ClsPric"),
                     ("last", "LastPric"), ("prev_close", "PrvsClsgPric")]:
            out[k] = num(col(df, c))
        out["volume"] = as_int(col(df, "TtlTradgVol"))
        out["value_rs"] = num(col(df, "TtlTrfVal"))
        out["trades"] = as_int(col(df, "TtlNbOfTxsExctd"))
    out["src_format"] = fmt
    return out[CM_COLUMNS].reset_index(drop=True)


PARSERS = {"fo": parse_fo, "cm": parse_cm}


def sanity(df: pd.DataFrame, d: dt.date) -> list[str]:
    """Cheap checks that flag a wrong or damaged file."""
    notes = []
    if df.empty:
        notes.append("no rows")
        return notes
    dates = set(df["trade_date"].dropna())
    if dates and dates != {d}:
        notes.append(f"file dated {sorted(dates)[:3]}, asked for {d}")
    bad = (df["high"] < df["low"]).sum()
    if bad:
        notes.append(f"{bad} rows with high < low")
    if df["symbol"].isna().any():
        notes.append(f"{df['symbol'].isna().sum()} rows without symbol")
    return notes
