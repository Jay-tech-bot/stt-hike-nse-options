"""Day-by-day download loops. Missing weekday files are logged as 'missing' (usually a holiday)."""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import bhavcopy, indices, tbill
from .calendar import candidate_days
from .http import Fetcher
from .payload import BadPayload, _looks_html, read_table
from .store import Store

log = logging.getLogger("sttdata")


def _try_urls(fetcher, urls):
    """Return (fmt, url, content, tried) for the first URL that serves a file."""
    tried = []
    for fmt, url in urls:
        r = fetcher.get(url)
        tried.append(f"{r.status or r.error}:{url.rsplit('/', 1)[-1]}")
        if r.ok and not _looks_html(r.content):
            return fmt, url, r.content, tried
        if r.ok:
            tried[-1] = f"html-page:{url.rsplit('/', 1)[-1]}"
    return None, None, None, tried


def _miss_status(tried) -> str:
    """'missing' when NSE says not found (usually a holiday); 'blocked' when every try was refused or failed."""
    codes = [t.split(":", 1)[0] for t in tried]
    return "missing" if any(c in ("404", "html-page") for c in codes) else "blocked"


def fetch_bhavcopy(seg: str, start: dt.date, end: dt.date, store: Store, fetcher: Fetcher | None = None,
                   holidays=None, force=False, keep_raw=True) -> dict:
    fetcher = fetcher or Fetcher()
    parse = bhavcopy.PARSERS[seg]
    stats = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    for d in candidate_days(start, end, holidays):
        if not force and store.has_clean(seg, d):
            stats["skipped"] += 1
            continue
        fmt, url, content, tried = _try_urls(fetcher, bhavcopy.candidate_urls(seg, d))
        if content is None:
            why = _miss_status(tried)
            stats[why] = stats.get(why, 0) + 1
            store.log(dataset=seg, date=d, status=why, note="; ".join(tried))
            log.info("%s %s %s %s", seg, d, why, tried)
            continue
        try:
            df = parse(read_table(content, url))
            notes = bhavcopy.sanity(df, d)
        except (BadPayload, ValueError, KeyError) as e:
            stats["error"] += 1
            store.log(dataset=seg, date=d, status="error", format=fmt, url=url, note=str(e)[:300])
            log.warning("%s %s parse error: %s", seg, d, e)
            continue
        sha = (store.save_raw(seg, d, url.rsplit("/", 1)[-1], content) if keep_raw
               else hashlib.sha256(content).hexdigest())
        store.save_clean(seg, d, df)
        stats["ok"] += 1
        store.log(dataset=seg, date=d, status="ok", format=df["src_format"].iat[0] if len(df) else fmt,
                  url=url, rows=len(df), sha256=sha, note="; ".join(notes))
        log.info("%s %s ok %d rows %s", seg, d, len(df), "; ".join(notes))
    return stats


def fetch_indices(start: dt.date, end: dt.date, store: Store, fetcher: Fetcher | None = None,
                  holidays=None, force=False, keep_raw=True) -> dict:
    fetcher = fetcher or Fetcher()
    stats = {"ok": 0, "skipped": 0, "missing": 0, "error": 0}
    for d in candidate_days(start, end, holidays):
        if not force and store.has_clean("indices", d):
            stats["skipped"] += 1
            continue
        fmt, url, content, tried = _try_urls(fetcher, indices.candidate_urls(d))
        if content is None:
            why = _miss_status(tried)
            stats[why] = stats.get(why, 0) + 1
            store.log(dataset="indices", date=d, status=why, note="; ".join(tried))
            continue
        try:
            df = indices.parse(read_table(content, url))
            notes = indices.sanity(df, d)
        except (BadPayload, ValueError, KeyError) as e:
            stats["error"] += 1
            store.log(dataset="indices", date=d, status="error", url=url, note=str(e)[:300])
            continue
        sha = store.save_raw("indices", d, indices.file_name(d), content) if keep_raw else ""
        store.save_clean("indices", d, df)
        stats["ok"] += 1
        store.log(dataset="indices", date=d, status="ok", format="snapshot", url=url, rows=len(df),
                  sha256=sha, note="; ".join(notes))
    return stats


def build_index_series(store: Store, start: str, end: str, names: dict[str, str] | None = None) -> dict:
    """Write clean/series/<name>.csv (OHLC per trading day) from the daily snapshots."""
    from .store import load
    names = names or indices.DEFAULT_SERIES
    df = load("indices", start, end, store.root)
    written = {}
    if df.empty:
        return written
    for key, idx in names.items():
        s = df[df["index_name"] == idx.upper()].sort_values("trade_date")
        if s.empty:
            continue
        p = store.series_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        s.assign(trade_date=s["trade_date"].dt.date)[["trade_date", "open", "high", "low", "close"]] \
            .to_csv(p, index=False)
        written[key] = (str(p), len(s))
    return written


def fetch_vix_api(start: dt.date, end: dt.date, store: Store, fetcher: Fetcher | None = None) -> Path:
    """Fallback: India VIX from NSE's JSON endpoint, in chunks of up to ~1 year."""
    fetcher = fetcher or Fetcher()
    fetcher.warm_up()
    frames, s = [], start
    while s <= end:
        e = min(end, s + dt.timedelta(days=360))
        r = fetcher.get(indices.VIX_API, params={"from": f"{s:%d-%m-%Y}", "to": f"{e:%d-%m-%Y}"})
        if r.ok:
            frames.append(indices.parse_vix_api(r.content))
        else:
            log.warning("VIX API %s..%s failed: %s", s, e, r.status or r.error)
        s = e + dt.timedelta(days=1)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    p = store.series_path("india_vix_api")
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def fetch_tbill(store: Store, urls=None, files=None, fetcher: Fetcher | None = None, days=None) -> dict:
    frames = []
    for path in files or []:
        frames.append(tbill.parse(Path(path).read_bytes(), str(path)))
    if urls is None and not files:
        urls = tbill.DEFAULT_URLS
    for url in urls or []:
        fetcher = fetcher or Fetcher()
        r = fetcher.get(url)
        if not r.ok:
            log.warning("T-bill %s failed: %s", url, r.status or r.error)
            store.log(dataset="tbill", date="", status="missing", url=url, note=str(r.status or r.error))
            continue
        name = url.rsplit("/", 1)[-1]
        p = store.root / "raw" / "tbill" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        df = tbill.parse(r.content, name)
        frames.append(df)
        store.log(dataset="tbill", date="", status="ok", url=url, rows=len(df),
                  sha256=hashlib.sha256(r.content).hexdigest())
    if not frames:
        return {}
    auctions = tbill.combine(frames)
    out = {}
    p = store.series_path("tbill91_auctions")
    p.parent.mkdir(parents=True, exist_ok=True)
    auctions.to_csv(p, index=False)
    out["auctions"] = (str(p), len(auctions))
    if days:
        daily = tbill.to_daily(auctions, days)
        stale = daily[daily["days_since_auction"].isna() | (daily["days_since_auction"] > tbill.STALE_DAYS)]
        if len(stale):
            log.warning("T-bill: %d of %d trading days have no auction within %d days (oldest gap %s days, "
                        "%s to %s); pass a newer RBI file with --url or --file",
                        len(stale), len(daily), tbill.STALE_DAYS, stale["days_since_auction"].max(),
                        stale["trade_date"].min(), stale["trade_date"].max())
        p2 = store.series_path("tbill91_daily")
        daily.to_csv(p2, index=False)
        out["daily"] = (str(p2), len(daily))
    return out


def trading_days_from_store(store: Store) -> list[dt.date]:
    m = store.manifest()
    if m.empty:
        return []
    ok = m[(m["status"] == "ok") & m["dataset"].isin(["fo", "cm", "indices"])]
    return sorted({dt.date.fromisoformat(x) for x in ok["date"].dropna() if x})


def crosscheck(d: dt.date, fetcher: Fetcher | None = None) -> pd.DataFrame:
    """Download both F&O formats for one date and compare them, to pin down UDiFF units.

    NSE published both files for a few days around the July 2024 switch; pick such a date.
    """
    fetcher = fetcher or Fetcher()
    got = {}
    for fmt, url in bhavcopy.candidate_urls("fo", d):
        if fmt in got:
            continue
        r = fetcher.get(url)
        if r.ok:
            got[fmt] = bhavcopy.parse_fo(read_table(r.content, url))
    if set(got) != {"legacy", "udiff"}:
        raise SystemExit(f"need both formats for {d}; got {sorted(got)}")
    key = ["instrument", "symbol", "expiry", "strike", "option_type"]
    L = got["legacy"].copy()
    U = got["udiff"].copy()
    for f in (L, U):
        f["strike"] = f["strike"].fillna(0).round(2)
        f["option_type"] = f["option_type"].fillna("XX")
    lot = pd.to_numeric(U["lot_size"], errors="coerce").astype(float)
    U["tv_per_lot"] = pd.to_numeric(U["contracts"], errors="coerce").astype(float) / lot.where(lot > 0)
    L["tv_per_lot"] = np.nan
    m = L.merge(U, on=key, suffixes=("_legacy", "_udiff"))
    rows = []
    for name, a, b in [
        ("legacy CONTRACTS vs udiff TtlTradgVol", "contracts_legacy", "contracts_udiff"),
        ("legacy CONTRACTS vs udiff TtlTradgVol / lot", "contracts_legacy", "tv_per_lot_udiff"),
        ("legacy value (lakh*1e5) vs udiff TtlTrfVal", "value_rs_legacy", "value_rs_udiff"),
        ("legacy OPEN_INT vs udiff OpnIntrst", "oi_legacy", "oi_udiff"),
        ("legacy CLOSE vs udiff ClsPric", "close_legacy", "close_udiff"),
    ]:
        x = pd.to_numeric(m[a], errors="coerce").astype(float)
        y = pd.to_numeric(m[b], errors="coerce").astype(float)
        ok = x.notna() & y.notna() & (x != 0)
        rows.append({"check": name, "matched_rows": int(ok.sum()),
                     "share_equal": float((abs(x[ok] - y[ok]) <= 1e-6 * abs(x[ok]).clip(lower=1)).mean()) if ok.any() else None,
                     "median_ratio_udiff_to_legacy": float((y[ok] / x[ok]).median()) if ok.any() else None})
    return pd.DataFrame(rows)
