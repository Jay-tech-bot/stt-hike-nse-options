# STT hike study: data downloader

Downloads and tidies the public data for the study of the 1 April 2026 STT hike on NSE F&O:

| Dataset | Source (official, public) | What you get |
|---|---|---|
| F&O bhavcopy | NSE daily bhavcopy, old and new (UDiFF) formats | one tidy file per day: every future and option contract |
| Cash bhavcopy | NSE daily bhavcopy, old and new formats | one tidy file per day: every stock |
| Nifty 50, India VIX, Nifty Bank | NSE daily index snapshot `ind_close_all_DDMMYYYY.csv` | daily OHLC series |
| 91-day T-bill yield | RBI auction results (Handbook table, DBIE or WSS export) | auction yields, carried forward to trading days |

## Run it (on your Mac)

```bash
cd stt-data
python3 -m pip install -r requirements.txt

# everything for the study window (pre-period from mid-2025, post-period to date)
python3 -m sttdata all --start 2025-07-01 --end 2026-12-16 -v

# or piece by piece
python3 -m sttdata bhavcopy --segment fo --start 2026-01-01 --end 2026-01-31
python3 -m sttdata indices  --start 2025-07-01 --end 2026-12-16
python3 -m sttdata tbill --file ~/Downloads/dbie_91d_tbill.xlsx
python3 -m sttdata status        # counts, holiday gaps, warnings
```

Re-running is safe: days already saved are skipped, so an interrupted run just continues
(`--force` re-downloads). One request every 0.6 s; a full year of F&O + cash + indices is
about 750 files and 10 to 15 minutes.

**Colab:** upload the folder (or keep it on Drive), then `!pip install -r requirements.txt` and
the same commands with `!`. NSE often refuses requests from cloud servers, so if the
status shows `blocked`, download on the Mac and copy `data/` to Drive.

In a notebook:

```python
from sttdata.store import load
fo = load("fo", "2026-01-01", "2026-06-30")        # pandas DataFrame, one row per contract-day
cm = load("cm", "2026-01-01", "2026-06-30")
vix = pd.read_csv("data/clean/series/india_vix.csv", parse_dates=["trade_date"])
regular = fo[fo.session_type == "regular"]          # drop flagged special sessions if needed
```

`load()` adds a `session_type` column: `regular` for normal days, or a label for a special
session that NSE traded on a listed holiday. The only one in the study window is
**21 Oct 2025, `muhurat`**: Diwali Laxmi Pujan, a one-hour evening Muhurat trading session
with full F&O and cash bhavcopies. Its data is kept and flagged, not dropped (list in
`sttdata/calendar.py`, `SPECIAL_SESSIONS`). The 2026 Muhurat session fell on Sunday 8 Nov
and is not downloaded, because the tool only fetches weekdays.

## The study panel

`python3 -m sttdata panel` builds three tables in `data/processed/` (never committed) from the
tidy files. Period dates are settings: `--pre-start 2025-07-01 --pre-end 2026-01-31
--post-start 2026-04-01 --post-end 2026-12-16` are the defaults; days between pre and post are
labelled `gap`. About 4 minutes for the full window.

| File | One row per | Main columns |
|---|---|---|
| `options_panel.csv.gz` | traded option contract per day | prices, contracts, premium and notional value, OI, dte, forward and its source, log-moneyness, r, Black-76 IV and `iv_status`, Corwin-Schultz and Abdi-Ranaldo spreads, Amihud |
| `underlying_day.csv.gz` | index or F&O stock per day | option and futures totals, put-call ratios, cash volume and value, underlying close, front future, 30-day ATM IV, median spreads, return, 21-day realised vol, India VIX |
| `market_day.csv.gz` | trading day | totals split index / stock, all-EQ cash value, Nifty return, realised vol and ATM IV, India VIX, r |
| `panel_meta.json` | build | settings, row counts, IV outcomes, forward sources |

Method: IV is Black-76 on the settle price, off the same-expiry future's settle when there is
one, otherwise off the put-call-parity forward from the chain (median of the five strikes
nearest the money with both legs traded); r = ln(1 + 91-day T-bill yield); T = calendar days
/ 365. `iv_status` says why a row has no IV: `expiry_day`, `price_nonpos` (NSE settle 0,
mostly 5-paise far-OTM stock options), `below_intrinsic` (stale deep-ITM settles),
`no_forward`, `above_upper`, `at_bound`. For IV work, out-of-the-money rows near the money are
the reliable ones. Spreads use the contract's previous regular trading day, so a contract that
did not trade the day before has blanks; a special session is never the "previous day".
Premium traded = NSE turnover - strike x quantity (NSE's option turnover is notional).
Every table carries `period` and `session_type`.

## Before you rely on it: three checks on real files

These scripts were built and tested on a machine that cannot reach nseindia.com or rbi.org.in,
so the tests use files rebuilt from NSE's published column layouts, not real downloads.

1. `python3 -m sttdata crosscheck --date 2024-07-05` downloads both F&O formats for one day
   and compares them. It confirms the unit of the new format's `TtlTradgVol`. Checked on real
   files for 2024-07-05: `TtlTradgVol` equals legacy `CONTRACTS` on 12,531 of 12,531 matched
   rows (and `TtlTradgVol / NewBrdLotQty` on none), so it is a count of contracts. The parser
   uses it as `contracts` and sets `volume = contracts x lot_size`. The row
   "legacy CONTRACTS vs udiff TtlTradgVol" should show share_equal 1.0. (Pick any date both
   formats exist for.)
2. Run a short range on each side of each change, e.g.
   `bhavcopy --start 2024-07-03 --end 2024-07-10`, `--start 2026-05-06 --end 2026-05-13`,
   `--start 2026-07-30 --end 2026-08-05`, then `status`. Every weekday should be `ok` or a real holiday.
3. Compare one day by eye with NSE's format readme, linked as "readme.xlsx" next to the
   UDiFF bhavcopy on NSE's All Reports > Derivatives page.

## Folder layout

```
stt-data/
  sttdata/            the package (python3 -m sttdata ...)
    bhavcopy.py       URLs + parsers for both bhavcopy formats (F&O, cash)
    indices.py        daily index snapshot; India VIX API fallback
    tbill.py          RBI 91-day T-bill parser, carry-forward to trading days
    download.py       day-by-day download loops, crosscheck
    store.py          folders, manifest, load()
    payload.py        zip / csv / Excel-named-csv / HTML-error detection
  tests/              offline tests (python3 -m pytest -q tests)
  data/               created on first run, not meant for git
    raw/<dataset>/<YYYY>/...          files exactly as NSE / RBI served them
    clean/<dataset>/<YYYY>/<dataset>_<YYYYMMDD>.csv.gz
    clean/series/nifty50.csv, india_vix.csv, nifty_bank.csv, tbill91_auctions.csv, tbill91_daily.csv
    manifest.csv      one line per attempt: dataset, date, status, url, rows, sha256, note
```

Statuses in `manifest.csv`: `ok`; `missing` (NSE said not found, almost always a holiday);
`blocked` (refused or no connection: rerun from another network); `error` (file came but did
not parse; the note says why). `--holidays file.txt` (one YYYY-MM-DD per line) skips known
holidays without asking NSE.

## Tidy columns

**F&O** (`fo`): trade_date, instrument (FUTIDX, FUTSTK, OPTIDX, OPTSTK), symbol, expiry, strike,
option_type (CE/PE, blank for futures), open, high, low, close, last, prev_close, settle,
underlying, volume, contracts, value_rs, oi, chg_oi, trades, lot_size, src_format.

**Cash** (`cm`): trade_date, symbol, series, isin, open, high, low, close, last, prev_close,
volume (shares), value_rs, trades, src_format.

Units and gaps by format:

| Field | Old format (to 5 Jul 2024) | New UDiFF format (from 8 Jul 2024) |
|---|---|---|
| contracts | `CONTRACTS` as given | `TtlTradgVol` (a count of contracts; check 1 above) |
| volume | not in the file (blank) | `TtlTradgVol x NewBrdLotQty` (shares / index units) |
| value_rs | `VAL_INLAKH x 100,000` | `TtlTrfVal` |
| oi | `OPEN_INT` | `OpnIntrst` |
| last, prev_close, underlying, trades, lot_size | not in the file | given |

All numbers are read as text first and converted to 64-bit types, so a widened field
(for example a longer volume field) cannot overflow or lose digits; a 17-digit volume is
covered by the tests.

## Dates that matter for the study

- **8 Jul 2024**: NSE's old CSV bhavcopies stopped; the UDiFF bhavcopy replaced them. The script
  picks the format by date and falls back to the other if the expected file is absent.
- **1 Apr 2026**: STT hike (NSE circular of 31 Mar 2026, per your research notes).
- **9 May 2026**: your notes say the bhavcopy Total Volume field widened from 10 to 17
  characters. I found no NSE notice for it; it would matter for fixed-width files, not these
  CSVs, and the parser handles long values either way.
- **3 Aug 2026**: a third-party write-up says the closing auction session went live for stocks
  with derivatives, so their cash-market close became the auction price from that day. Not
  checked against NSE; if true, stock closes after 3 Aug 2026 are measured differently.
- **12 Oct 2026**: NSE stopped the .MS/.MD extranet bhavcopy formats (circular 48/2026); the
  website CSVs used here continue.

## The T-bill series

RBI does not publish one simple daily file. `tbill` reads any RBI file that has a column with
"yield" in its header (Handbook table "Auctions of 91-Day Government of India Treasury Bills",
or a DBIE export), and also the current WSS table 5 "Ratios and Rates" (row "91-Day Treasury
Bill (Primary) Yield", one column per week ended Friday, dated to that week's Wednesday
auction). It keeps one yield per auction (implicit yield at cut-off) and writes it forward to
each trading day with `days_since_auction` (no look-ahead).

By default it reads nine RBI files that together cover auctions from 3 Jul 2024 to 2 Dec 2026:
the Handbook 2024-25 (table 217) and 2025-26 (table 218) editions, to 24 Jun 2026 with four
decimals, and the WSS table 5 of 7 and 14 Aug, 11 Sep, 9 Oct, 6 Nov, 4 and 11 Dec 2026 for
July to early December 2026 with two decimals. RBI lists no 91-day auction for the week ended
23 Oct 2026 (".." in the table). For later dates pass a newer Handbook table or WSS table 5 (RBI site > Publications >
Weekly Statistical Supplement > the issue's "Ratios and Rates" XLSX) with `--url`, or a DBIE
export with `--file`. Where files overlap, Handbook/DBIE values beat WSS values; otherwise the
later file wins. If any trading day is more than 10 days past its last auction, `tbill` logs a
warning naming the days, so a stale series no longer passes silently.

## India VIX fallback

India VIX comes from the daily index snapshot. If a snapshot lacks it, `python3 -m sttdata
vix-api --start ... --end ...` pulls it from NSE's VIX history endpoint (needs a normal home
connection; this path is untested against the live site).

## Not included yet

Spread estimates from OHLC, GIFT Nifty data and NSE's fixed-width `.DAT` bhavcopy are not here.
