"""91-day Treasury bill yield from RBI files.

RBI publishes the weekly 91-day auction results (implicit yield at cut-off price) in:
  * the Handbook of Statistics on Indian Economy, table "Auctions of 91-Day Government of
    India Treasury Bills" (yearly edition, XLSX), and
  * the Weekly Statistical Supplement table 10 and the DBIE database (exports as XLSX/CSV).
The parser below reads any of these: it looks for the header row that mentions "yield",
takes the yield column (preferring "implicit yield at cut-off") and the column that holds
auction dates. Output: one row per auction, plus a version carried forward to trading days.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Default sources, oldest first, together covering auctions from 3 Jul 2024 to 2 Dec 2026:
#   * Handbook 2024-25, table 217 (29 Aug 2025): auctions 3 Jul 2024 - 30 Jul 2025, 4 decimals.
#   * Handbook 2025-26, table 218 (31 Jul 2026): auctions 23 Jul 2025 - 24 Jun 2026, 4 decimals.
#   * Weekly Statistical Supplement table 5 "Ratios and Rates", issues of 7 and 14 Aug,
#     11 Sep, 9 Oct, 6 Nov, 4 and 11 Dec 2026: 91-day primary yield for the weeks ended
#     3 Jul - 4 Dec 2026, 2 decimals. RBI shows ".." (no auction) for the week ended 23 Oct 2026.
# Newer Handbook editions and WSS issues get new addresses; pass them with --url, or pass a
# DBIE export with --file. Handbook values win over WSS values for the same auction.
DEFAULT_URLS = [
    "https://rbidocs.rbi.org.in/rdocs/Publications/DOCs/217T_29082025F979DE4CDE764A0288947CC019483688.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Publications/DOCs/218T_HBIE31072026D5086AE4949E4B9E80DEE6FC431C0761.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_07082026EA952214D2854045B607D8DE66BF7163.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_14082026C08F4961FB6A47CE8A837F8A31147F54.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_11092026AFCBA838B55847A4B67921545D9D942B.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_091020265E2B8430322D4649B667B5808E1FC6A0.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_06112026CA8D34FCE4534126B321939D0E8B29B2.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_0412202607899CAE82A248C0B0543C822350473F.XLSX",
    "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_111220264AC3B1E3382D45E4A39F2CF02FAF19B1.XLSX",
]
WSS_RATES_TAG = "wss-rates"   # marks rows from the 2-decimal WSS table (lower priority in combine)
STALE_DAYS = 10               # auctions are weekly; older carried-forward values get a warning


def _read_any(content: bytes, name: str) -> dict[str, pd.DataFrame]:
    n = name.lower()
    if n.endswith((".xlsx", ".xls")) or content[:2] == b"PK" or content[:4] == b"\xd0\xcf\x11\xe0":
        return pd.read_excel(io.BytesIO(content), sheet_name=None, header=None, dtype=object)
    text = content.decode("utf-8-sig", errors="replace")
    return {"csv": pd.read_csv(io.StringIO(text), header=None, dtype=object)}


def _to_date(v):
    if isinstance(v, pd.Timestamp):
        return v.normalize()
    if hasattr(v, "year") and hasattr(v, "month"):
        return pd.Timestamp(v).normalize()
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.NaT
    s = str(v).strip()
    if not s or len(s) < 6 or not any(ch.isdigit() for ch in s):
        return pd.NaT
    return pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce")


def _to_float(v):
    try:
        f = float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return np.nan
    return f


def parse_sheet(sh: pd.DataFrame) -> pd.DataFrame:
    sh = sh.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if sh.empty:
        return pd.DataFrame()
    # header text per column = all text in the first rows that come before the data
    text_rows = []
    for i in range(min(len(sh), 15)):
        row = sh.iloc[i]
        if any(isinstance(_to_date(v), pd.Timestamp) and not pd.isna(_to_date(v)) for v in row.iloc[:2]):
            break
        text_rows.append(i)
    header = [" ".join(str(sh.iat[i, j]) for i in text_rows if pd.notna(sh.iat[i, j])).lower()
              for j in range(sh.shape[1])]
    ycols = [j for j, h in enumerate(header) if "yield" in h]
    if not ycols:
        return pd.DataFrame()
    implicit = [j for j in ycols if "implicit" in header[j] or "cut" in header[j]]
    yj = (implicit or ycols)[0]
    body = sh.iloc[len(text_rows):]
    # date column: the one where most cells parse as dates
    best, best_hits = None, 0
    for j in range(sh.shape[1]):
        if j == yj:
            continue
        hits = body.iloc[:, j].map(lambda v: pd.notna(_to_date(v))).sum()
        if hits > best_hits:
            best, best_hits = j, hits
    if best is None or best_hits == 0:
        return pd.DataFrame()
    out = pd.DataFrame({
        "auction_date": body.iloc[:, best].map(_to_date),
        "yield_pct": body.iloc[:, yj].map(_to_float),
    }).dropna()
    out = out[(out["yield_pct"] > 0) & (out["yield_pct"] < 25)]   # drops amount columns read by mistake
    return out


_MONTHDAY = re.compile(r"^([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})$")


def _year(v):
    f = _to_float(v)
    return int(f) if not np.isnan(f) and f == int(f) and 1990 <= f <= 2100 else None


def parse_wss_rates(sh: pd.DataFrame) -> pd.DataFrame:
    """WSS table 5 "Ratios and Rates": the row "91-Day Treasury Bill (Primary) Yield" under the
    "Item/Week Ended" block. Each column is a week ended on a Friday; the yield is that week's
    Wednesday auction, so auction_date = week end - 2 days (checked against the Handbook for
    the weeks ended 29 May - 26 Jun 2026: same auctions, values equal to 2 decimals)."""
    sh = sh.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    first = sh.iloc[:, 0].astype("string").fillna("")
    lab = first.str.contains("week ended", case=False)
    row = first.str.contains("91-day treasury bill", case=False) & first.str.contains("yield", case=False)
    if not lab.any() or not row.any():
        return pd.DataFrame()
    L = int(np.flatnonzero(lab)[0])
    R = [i for i in np.flatnonzero(row) if i > L]
    if not R:
        return pd.DataFrame()
    R = R[0]
    near = range(max(L - 1, 0), min(L + 2, len(sh)))
    year, out = None, []
    for j in range(1, sh.shape[1]):
        y = next((_year(sh.iat[i, j]) for i in near if _year(sh.iat[i, j])), None)
        year = y or year
        md = next((_MONTHDAY.match(str(sh.iat[i, j]).strip()) for i in near
                   if isinstance(sh.iat[i, j], str) and _MONTHDAY.match(sh.iat[i, j].strip())), None)
        val = _to_float(sh.iat[R, j])
        if md is None or year is None or np.isnan(val):
            continue
        week_end = pd.to_datetime(f"{md.group(2)} {md.group(1)} {year}", format="%d %b %Y", errors="coerce")
        if pd.isna(week_end):
            continue
        out.append({"auction_date": week_end - pd.Timedelta(days=2), "yield_pct": val})
    df = pd.DataFrame(out)
    return df[(df["yield_pct"] > 0) & (df["yield_pct"] < 25)] if not df.empty else df


def parse(content: bytes, name: str) -> pd.DataFrame:
    sheets = _read_any(content, name).values()
    wss = [f for f in (parse_wss_rates(sh) for sh in sheets) if not f.empty]
    if wss:
        df = pd.concat(wss, ignore_index=True)
        df["auction_date"] = pd.to_datetime(df["auction_date"]).dt.date
        df["source"] = f"{Path(name).name} ({WSS_RATES_TAG})"
        return df.drop_duplicates("auction_date", keep="last").sort_values("auction_date").reset_index(drop=True)
    frames = [parse_sheet(sh) for sh in sheets]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise ValueError(f"no 91-day yield column found in {name}")
    df = pd.concat(frames, ignore_index=True)
    df["auction_date"] = pd.to_datetime(df["auction_date"]).dt.date
    df["source"] = Path(name).name
    return df.drop_duplicates("auction_date", keep="last").sort_values("auction_date").reset_index(drop=True)


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Where two files cover the same auction, a 4-decimal file (Handbook, DBIE) beats the
    2-decimal WSS rates table; otherwise the later file wins."""
    df = pd.concat(frames, ignore_index=True)
    df["_rank"] = (~df["source"].astype(str).str.contains(WSS_RATES_TAG, regex=False)).astype(int)
    df = df.sort_values("_rank", kind="stable").drop_duplicates("auction_date", keep="last")
    return df.drop(columns="_rank").sort_values("auction_date").reset_index(drop=True)


def to_daily(auctions: pd.DataFrame, days) -> pd.DataFrame:
    """Carry each auction yield forward to the given trading days (no look-ahead)."""
    a = auctions.copy()
    a["auction_date"] = pd.to_datetime(a["auction_date"])
    d = pd.DataFrame({"trade_date": pd.to_datetime(sorted(set(days)))})
    out = pd.merge_asof(d, a.sort_values("auction_date"), left_on="trade_date",
                        right_on="auction_date", direction="backward")
    out["days_since_auction"] = (out["trade_date"] - out["auction_date"]).dt.days
    out["trade_date"] = out["trade_date"].dt.date
    out["auction_date"] = out["auction_date"].dt.date
    return out[["trade_date", "yield_pct", "auction_date", "days_since_auction", "source"]]
