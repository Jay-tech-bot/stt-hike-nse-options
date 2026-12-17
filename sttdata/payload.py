"""Turn a downloaded payload (zip / csv / Excel-named-csv / HTML error page) into a DataFrame."""
from __future__ import annotations

import io
import zipfile

import pandas as pd


class BadPayload(ValueError):
    """The server answered, but not with a data file (HTML error page, empty zip...)."""


def _looks_html(b: bytes) -> bool:
    head = b[:512].lstrip().lower()
    return head.startswith(b"<!doctype") or head.startswith(b"<html") or b"<html" in head


def read_table(content: bytes, name_hint: str = "") -> pd.DataFrame:
    """Read every column as text, so widened numeric fields can never overflow or be truncated."""
    if not content:
        raise BadPayload("empty response")
    if _looks_html(content):
        raise BadPayload("got an HTML page, not a data file")
    if content[:2] == b"PK":
        zf = zipfile.ZipFile(io.BytesIO(content))
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if not names:
            raise BadPayload("empty zip")
        # an .xlsx is also a zip: detect it by its internal layout
        if any(n.startswith("xl/") for n in names):
            return pd.read_excel(io.BytesIO(content), dtype=str)
        member = next((n for n in names if n.lower().endswith(".csv")), names[0])
        return read_table(zf.read(member), member)
    if content[:4] == b"\xd0\xcf\x11\xe0":  # legacy .xls served under a .csv name
        return pd.read_excel(io.BytesIO(content), dtype=str)
    text = content.decode("utf-8-sig", errors="replace")
    df = pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)
    if df.shape[1] < 3:
        raise BadPayload(f"unexpected table shape {df.shape} in {name_hint or 'payload'}")
    return df


def norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip()
    return df


def col(df: pd.DataFrame, *names: str):
    """Find a column by any of several names, ignoring case and spaces."""
    want = {n.replace(" ", "").upper() for n in names}
    for c in df.columns:
        if c.replace(" ", "").upper() in want:
            return df[c]
    return None


def num(s) -> pd.Series:
    """Numeric conversion that tolerates commas, '-' and blanks. Uses float64 / Int64 (64-bit)."""
    if s is None:
        return None
    s = s.astype("string").str.replace(",", "", regex=False).str.strip()
    s = s.mask(s.isin(["", "-", "NA", "N.A.", "nan", "None"]))
    return pd.to_numeric(s, errors="coerce")


def as_int(s) -> pd.Series:
    """Exact 64-bit integers (no float round trip), so very long volume fields stay exact."""
    if s is None:
        return None
    s = s.astype("string").str.replace(",", "", regex=False).str.strip()
    s = s.mask(s.isin(["", "-", "NA", "N.A.", "nan", "None"]))
    whole = s.str.fullmatch(r"[+-]?\d+(\.0+)?").fillna(False)
    out = pd.Series(pd.array([pd.NA] * len(s), dtype="Int64"), index=s.index)
    if whole.any():
        out[whole] = pd.array([int(x.split(".")[0]) for x in s[whole]], dtype="Int64")
    frac = s.notna() & ~whole
    if frac.any():
        out[frac] = pd.to_numeric(s[frac], errors="coerce").round().astype("Int64")
    return out
