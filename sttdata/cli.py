"""Command line: python -m sttdata <command> ...   (run `python -m sttdata -h`)."""
from __future__ import annotations

import argparse
import datetime as dt
import logging

from . import download
from .calendar import load_holidays, parse_date
from .http import Fetcher
from .store import Store


def _common(p):
    p.add_argument("--data-dir", default="data", help="output folder (default: ./data)")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv", help="tidy file format")
    p.add_argument("--delay", type=float, default=0.6, help="seconds between requests (be polite to NSE)")
    p.add_argument("-v", "--verbose", action="store_true")


def _range(p):
    p.add_argument("--start", required=True, type=parse_date, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, type=parse_date, help="YYYY-MM-DD")
    p.add_argument("--holidays", help="optional file of NSE holidays, one YYYY-MM-DD per line")
    p.add_argument("--force", action="store_true", help="re-download days already saved")
    p.add_argument("--no-raw", action="store_true", help="don't keep the original files")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sttdata", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bhavcopy", help="F&O and/or cash bhavcopy for a date range")
    b.add_argument("--segment", choices=["fo", "cm", "both"], default="both")
    _range(b); _common(b)

    i = sub.add_parser("indices", help="daily index snapshot (Nifty 50, India VIX, ...) + series files")
    _range(i); _common(i)

    v = sub.add_parser("vix-api", help="fallback: India VIX history from NSE's JSON endpoint")
    v.add_argument("--start", required=True, type=parse_date)
    v.add_argument("--end", required=True, type=parse_date)
    _common(v)

    t = sub.add_parser("tbill", help="91-day T-bill auction yields from RBI files")
    t.add_argument("--url", action="append", help="RBI XLSX/CSV address (repeatable)")
    t.add_argument("--file", action="append", help="RBI/DBIE file you downloaded yourself (repeatable)")
    _common(t)

    a = sub.add_parser("all", help="bhavcopy (fo+cm) + indices + T-bill for a date range")
    _range(a); _common(a)

    c = sub.add_parser("crosscheck", help="compare legacy vs UDiFF F&O files for one date")
    c.add_argument("--date", required=True, type=parse_date)
    _common(c)

    pn = sub.add_parser("panel", help="build the study panel (options, underlying-day, market-day) in data/processed")
    pn.add_argument("--pre-start", type=parse_date, default=None, help="default 2025-07-01")
    pn.add_argument("--pre-end", type=parse_date, default=None, help="default 2026-01-31")
    pn.add_argument("--post-start", type=parse_date, default=None, help="default 2026-04-01")
    pn.add_argument("--post-end", type=parse_date, default=None, help="default 2026-12-16")
    _common(pn)

    s = sub.add_parser("status", help="summary of what has been downloaded")
    _common(s)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    store = Store(args.data_dir, args.format)
    fetcher = Fetcher(delay=args.delay)

    if args.cmd in ("bhavcopy", "all"):
        segs = ["fo", "cm"] if args.cmd == "all" or args.segment == "both" else [args.segment]
        hol = load_holidays(args.holidays)
        for seg in segs:
            st = download.fetch_bhavcopy(seg, args.start, args.end, store, fetcher, hol, args.force, not args.no_raw)
            print(f"{seg}: {st}")
            if st.get("blocked"):
                print("  some days were refused or failed to connect (status 'blocked' in manifest.csv);"
                      " NSE often refuses cloud servers, so run this on your own machine, then re-run to fill gaps")
    if args.cmd in ("indices", "all"):
        hol = load_holidays(args.holidays)
        st = download.fetch_indices(args.start, args.end, store, fetcher, hol, args.force, not args.no_raw)
        print(f"indices: {st}")
        for k, (p, n) in download.build_index_series(store, str(args.start), str(args.end)).items():
            print(f"  series {k}: {n} days -> {p}")
    if args.cmd in ("tbill", "all"):
        files = getattr(args, "file", None)
        urls = getattr(args, "url", None)
        out = download.fetch_tbill(store, urls, files, fetcher, download.trading_days_from_store(store))
        for k, (p, n) in out.items():
            print(f"tbill {k}: {n} rows -> {p}")
        if not out:
            print("tbill: nothing parsed (see manifest.csv)")
    if args.cmd == "vix-api":
        print("wrote", download.fetch_vix_api(args.start, args.end, store, fetcher))
    if args.cmd == "crosscheck":
        print(download.crosscheck(args.date, fetcher).to_string(index=False))
    if args.cmd == "panel":
        from .panel import PanelConfig, build
        cfg = PanelConfig(**{k: v for k, v in {"pre_start": args.pre_start, "pre_end": args.pre_end,
                                                 "post_start": args.post_start, "post_end": args.post_end}.items()
                             if v is not None})
        meta = build(args.data_dir, cfg)
        print(f"panel: {meta['days']} days, rows {meta['rows']}")
        print(f"  IV: {meta['iv_status']}")
        print(f"  forwards: {meta['forward_src']}")
        if meta["no_rate_days"]:
            print(f"  days with no T-bill rate (no IV): {len(meta['no_rate_days'])}")
    if args.cmd == "status":
        m = store.manifest()
        if m.empty:
            print("nothing downloaded yet")
        else:
            last = m.sort_values("fetched_at").drop_duplicates(["dataset", "date"], keep="last")
            print(last.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_string())
            miss = last[last["status"] == "missing"]
            if len(miss):
                print("\nweekdays with no file (check against NSE's holiday list):")
                for ds, g in miss.groupby("dataset"):
                    print(f"  {ds}: {', '.join(sorted(g['date'].dropna()))}")
            bad = last[last["note"].fillna("") != ""]
            bad = bad[bad["status"] == "ok"]
            if len(bad):
                print("\ndays saved with warnings:")
                print(bad[["dataset", "date", "note"]].to_string(index=False))
    return 0
