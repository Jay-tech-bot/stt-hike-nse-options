"""Offline tests: python -m pytest -q tests   (or: python tests/test_sttdata.py)"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from sttdata import bhavcopy, download, indices, tbill
from sttdata.payload import read_table
from sttdata.store import Store, load
import fixtures as fx

D_LEGACY = dt.date(2024, 7, 5)      # last legacy-format day
D_UDIFF0 = dt.date(2024, 7, 8)      # first UDiFF-only day
D_PRE = dt.date(2026, 1, 30)        # end of the study's pre-period
D_VOL_BEFORE = dt.date(2026, 5, 8)  # before the reported volume-field widening (9 May 2026)
D_VOL_AFTER = dt.date(2026, 5, 11)  # after it, with a 17-digit volume value
D_CAS = dt.date(2026, 8, 3)         # first day of the closing auction for F&O stocks


def test_url_patterns():
    assert bhavcopy.candidate_urls("fo", D_LEGACY)[0] == (
        "legacy", "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip")
    assert bhavcopy.candidate_urls("fo", D_PRE)[0] == (
        "udiff", "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20260130_F_0000.csv.zip")
    assert bhavcopy.candidate_urls("cm", D_LEGACY)[0][1].endswith("/EQUITIES/2024/JUL/cm05JUL2024bhav.csv.zip")
    assert bhavcopy.candidate_urls("cm", D_PRE)[0][1].endswith("/content/cm/BhavCopy_NSE_CM_0_0_0_20260130_F_0000.csv.zip")
    assert indices.candidate_urls(D_PRE)[0][1] == "https://nsearchives.nseindia.com/content/indices/ind_close_all_30012026.csv"


def test_fo_formats_map_to_same_schema():
    L = bhavcopy.parse_fo(read_table(fx.zipped("fo.csv", fx.legacy_fo(D_LEGACY))))
    U = bhavcopy.parse_fo(read_table(fx.zipped("fo.csv", fx.udiff_fo(D_PRE))))
    assert list(L.columns) == list(U.columns) == bhavcopy.FO_COLUMNS
    assert set(L["instrument"]) == set(U["instrument"]) == {"FUTIDX", "OPTIDX", "OPTSTK", "FUTSTK"}
    assert (L["trade_date"] == D_LEGACY).all() and (U["trade_date"] == D_PRE).all()
    # futures carry no strike / option type in either format
    for df in (L, U):
        fut = df[df["instrument"].str.startswith("FUT")]
        assert fut["strike"].isna().all() and fut["option_type"].isna().all()
    # legacy value is in lakh -> rupees
    assert L.loc[L.symbol.eq("NIFTY") & L.instrument.eq("FUTIDX"), "value_rs"].iat[0] == 4573125.5e5
    # UDiFF TtlTradgVol is contracts; volume = contracts x lot size (quantity)
    fut = U[U.instrument.eq("FUTIDX")]
    assert fut["contracts"].iat[0] == 3750000
    assert fut["volume"].iat[0] == 3750000 * 75
    assert L["src_format"].iat[0] == "legacy" and U["src_format"].iat[0] == "udiff"


def test_wide_volume_field_is_exact():
    before = bhavcopy.parse_fo(read_table(fx.zipped("fo.csv", fx.udiff_fo(D_VOL_BEFORE))))
    after = bhavcopy.parse_fo(read_table(fx.zipped("fo.csv", fx.udiff_fo(D_VOL_AFTER, big_volume=True))))
    ce = after[after.option_type.eq("CE")]
    assert ce["contracts"].iat[0] == 12345678901234567          # 17 digits, no float rounding
    assert ce["volume"].iat[0] == 12345678901234567 * 75        # exact product, still 64-bit
    for c in ("contracts", "volume"):
        assert str(after[c].dtype) == "Int64" == str(before[c].dtype)


def test_quantity_blank_when_lot_missing_or_overflow():
    q = bhavcopy._quantity(pd.Series([10, 10, 10, 2**62], dtype="Int64"),
                           pd.Series([75, pd.NA, 0, 75], dtype="Int64"))
    assert q.iat[0] == 750
    assert q.iloc[1:].isna().all()


def test_cm_formats():
    L = bhavcopy.parse_cm(read_table(fx.zipped("cm.csv", fx.legacy_cm(D_LEGACY))))
    U = bhavcopy.parse_cm(read_table(fx.zipped("cm.csv", fx.udiff_cm(D_CAS))))
    assert list(L.columns) == list(U.columns) == bhavcopy.CM_COLUMNS
    assert L.set_index("symbol").loc["RELIANCE", "volume"] == 5600000
    assert U.set_index("symbol").loc["TCS", "close"] == 3321.5
    assert (U["series"] == "EQ").all()


def test_bad_payloads():
    import pytest
    from sttdata.payload import BadPayload
    with pytest.raises(BadPayload):
        read_table(fx.HTML_404)
    with pytest.raises(BadPayload):
        read_table(b"")


def test_excel_served_as_csv():
    import io
    b = io.BytesIO()
    pd.read_csv(io.StringIO(fx.legacy_cm(D_LEGACY)), dtype=str).to_excel(b, index=False)
    df = bhavcopy.parse_cm(read_table(b.getvalue(), "cm.csv"))
    assert len(df) == 2


def test_download_loop_formats_holidays_resume(tmp_path):
    days = [D_LEGACY, D_UDIFF0, D_PRE, D_VOL_BEFORE, D_VOL_AFTER, D_CAS]
    files = {fx.url_for("fo", D_LEGACY, "legacy"): fx.zipped("fo.csv", fx.legacy_fo(D_LEGACY))}
    for d in days[1:]:
        files[fx.url_for("fo", d, "udiff")] = fx.zipped("fo.csv", fx.udiff_fo(d, big_volume=d == D_VOL_AFTER))
    # an HTML page served with status 200 on one day counts as missing, not as data
    files[fx.url_for("fo", dt.date(2026, 1, 29), "udiff")] = fx.HTML_404
    f = fx.FakeFetcher(files)
    store = Store(tmp_path)
    for a, b in [(D_LEGACY, D_UDIFF0), (dt.date(2026, 1, 29), D_PRE), (D_VOL_BEFORE, D_VOL_AFTER), (D_CAS, D_CAS)]:
        download.fetch_bhavcopy("fo", a, b, store, f)
    m = store.manifest()
    ok = m[m.status == "ok"]
    assert sorted(ok["date"]) == sorted(str(d) for d in days)
    assert set(m.loc[m.status == "missing", "date"]) == {"2026-01-29"}   # weekend 6-7 Jul skipped, not missing
    assert not any("2024-07-06" in c for c in f.calls)                    # weekends never requested
    df = load("fo", "2024-07-01", "2026-12-31", tmp_path)
    assert set(df.groupby("trade_date")["src_format"].first()) == {"legacy", "udiff"}
    assert (tmp_path / "raw" / "fo" / "2024" / "fo05JUL2024bhav.csv.zip").exists()
    # second run skips what is saved
    n = len(f.calls)
    st = download.fetch_bhavcopy("fo", D_LEGACY, D_UDIFF0, store, f)
    assert st["skipped"] == 2 and len(f.calls) == n


def test_fallback_to_other_format(tmp_path):
    # a UDiFF-era date where only a legacy-named file exists still loads
    d = dt.date(2024, 7, 9)
    f = fx.FakeFetcher({fx.url_for("fo", d, "legacy"): fx.zipped("fo.csv", fx.legacy_fo(d))})
    st = download.fetch_bhavcopy("fo", d, d, Store(tmp_path), f)
    assert st["ok"] == 1


def test_indices_and_series(tmp_path):
    days = [D_PRE, dt.date(2026, 4, 1)]
    f = fx.FakeFetcher({fx.index_url(d): fx.ind_close_all(d).encode() for d in days})
    store = Store(tmp_path)
    st = download.fetch_indices(D_PRE, dt.date(2026, 4, 1), store, f)
    assert st["ok"] == 2 and st["missing"] > 0      # the weekdays in between have no fixture
    out = download.build_index_series(store, "2026-01-01", "2026-12-31")
    vix = pd.read_csv(out["india_vix"][0])
    assert len(vix) == 2 and vix["close"].iat[0] == 13.42
    nifty = pd.read_csv(out["nifty50"][0])
    assert nifty["close"].iat[0] == 24390.25


def test_vix_api_parse():
    payload = json.dumps({"data": [
        {"EOD_TIMESTAMP": "01-Apr-2026", "EOD_OPEN_INDEX_VAL": 14.1, "EOD_HIGH_INDEX_VAL": 14.9,
         "EOD_LOW_INDEX_VAL": 13.8, "EOD_CLOSE_INDEX_VAL": 14.5},
        {"EOD_TIMESTAMP": "31-Mar-2026", "EOD_OPEN_INDEX_VAL": 13.0, "EOD_HIGH_INDEX_VAL": 14.2,
         "EOD_LOW_INDEX_VAL": 12.9, "EOD_CLOSE_INDEX_VAL": 14.0}]}).encode()
    df = indices.parse_vix_api(payload)
    assert list(df["trade_date"]) == [dt.date(2026, 3, 31), dt.date(2026, 4, 1)]
    assert df["close"].tolist() == [14.0, 14.5]


def test_tbill_parse_and_daily(tmp_path):
    a = tbill.parse(fx.rbi_table_xlsx(), "217T.xlsx")
    assert a["auction_date"].tolist() == [dt.date(2024, 7, 3), dt.date(2024, 7, 10), dt.date(2025, 7, 30)]
    assert a["yield_pct"].tolist() == [6.7837, 6.7451, 5.3989]
    days = [dt.date(2024, 7, 2), dt.date(2024, 7, 5), dt.date(2024, 7, 10), dt.date(2025, 8, 1)]
    d = tbill.to_daily(a, days)
    assert pd.isna(d["yield_pct"].iat[0])                     # before the first auction: no value
    assert d["yield_pct"].tolist()[1:] == [6.7837, 6.7451, 5.3989]
    # a DBIE-style CSV export also parses, and later files win on overlaps
    csv = b"Date,91-Day Treasury Bill Cut-off Yield (%)\n30-07-2025,5.40\n06-08-2025,5.45\n"
    b = tbill.parse(csv, "dbie.csv")
    c = tbill.combine([a, b])
    assert c.set_index("auction_date").loc[dt.date(2025, 7, 30), "yield_pct"] == 5.40
    store = Store(tmp_path)
    p = tmp_path / "dbie.csv"
    p.write_bytes(csv)
    out = download.fetch_tbill(store, urls=[], files=[str(p)], days=[dt.date(2025, 8, 7)])
    assert out["daily"][1] == 1


def test_crosscheck_reports_units():
    d = D_LEGACY
    leg = fx.legacy_fo(d)
    # build a UDiFF file for the same contracts the way NSE does: TtlTradgVol = contracts
    rows = []
    for _, r in bhavcopy.parse_fo(read_table(fx.zipped("x.csv", leg))).iterrows():
        tp = {"FUTIDX": "IDF", "OPTIDX": "IDO", "OPTSTK": "STO", "FUTSTK": "STF"}[r.instrument]
        lot = 25 if r.symbol == "NIFTY" else 250
        rows.append(fx.udiff_row(d, tp, r.symbol, r.expiry.isoformat(), "" if pd.isna(r.strike) else r.strike,
                                 r.option_type if isinstance(r.option_type, str) else "",
                                 r.open, r.high, r.low, r.close, int(r.contracts), r.value_rs, r.oi, lot))
    udf = fx.UDIFF_HDR + "\n" + "\n".join(rows) + "\n"
    f = fx.FakeFetcher({fx.url_for("fo", d, "legacy"): fx.zipped("a.csv", leg),
                        fx.url_for("fo", d, "udiff"): fx.zipped("b.csv", udf)})
    res = download.crosscheck(d, f).set_index("check")
    assert res.loc["legacy CONTRACTS vs udiff TtlTradgVol", "share_equal"] == 1.0
    assert res.loc["legacy CONTRACTS vs udiff TtlTradgVol / lot", "share_equal"] < 0.5
    assert res.loc["legacy CLOSE vs udiff ClsPric", "share_equal"] == 1.0


def test_blocked_is_not_holiday(tmp_path):
    class Refusing(fx.FakeFetcher):
        def get(self, url, params=None):
            from sttdata.http import Response
            return Response(403, b"", url)
    st = download.fetch_bhavcopy("fo", D_PRE, D_PRE, Store(tmp_path), Refusing({}))
    assert st.get("blocked") == 1 and st["missing"] == 0


def test_cli_status(tmp_path, capsys):
    from sttdata.cli import main
    main(["status", "--data-dir", str(tmp_path)])
    assert "nothing downloaded" in capsys.readouterr().out


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------- T-bill: WSS rates table, priority, staleness
def _wss_rates_xlsx(year_row: bool) -> bytes:
    import io
    rows = [["5. Ratios and Rates", None, None, None],
            ["(Per cent)", None, None, None]]
    if year_row:
        rows += [["Item/Week Ended", 2025, 2026, None],
                 [None, "Aug. 01", "Jul. 24", "Jul. 31"]]
    else:   # layout seen in the 14 Aug 2026 issue: dates on the label row, years one row up
        rows += [[None, 2025, 2026, None],
                 ["Item/Week Ended", "Aug. 01", "Jul. 24", "Jul. 31"]]
    rows += [[None, 1, 2, 3],
             ["Policy Repo Rate", 5.5, 5.25, 5.25],
             ["91-Day Treasury Bill (Primary) Yield", 5.4, 5.35, 5.34],
             ["182-Day Treasury Bill (Primary) Yield", 5.52, 5.61, 5.6]]
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, header=False, index=False)
    return buf.getvalue()


def test_wss_rates_table_both_layouts():
    for yr in (True, False):
        df = tbill.parse(_wss_rates_xlsx(yr), "5T_07082026.XLSX").set_index("auction_date")
        # week ended Friday -> Wednesday auction
        assert list(df.index) == [dt.date(2025, 7, 30), dt.date(2026, 7, 22), dt.date(2026, 7, 29)]
        assert list(df["yield_pct"]) == [5.4, 5.35, 5.34]        # the 91-day row, not 182-day
        assert df["source"].str.contains(tbill.WSS_RATES_TAG).all()


def test_handbook_beats_wss_for_same_auction():
    wss = tbill.parse(_wss_rates_xlsx(True), "5T.XLSX")
    hb = pd.DataFrame({"auction_date": [dt.date(2025, 7, 30)], "yield_pct": [5.397], "source": ["217T.XLSX"]})
    for order in ([hb, wss], [wss, hb]):
        c = tbill.combine(order).set_index("auction_date")
        assert c.loc[dt.date(2025, 7, 30), "yield_pct"] == 5.397
        assert c.loc[dt.date(2026, 7, 29), "yield_pct"] == 5.34


def test_stale_tbill_days_warn(tmp_path, caplog):
    import logging
    p = tmp_path / "wss.xlsx"
    p.write_bytes(_wss_rates_xlsx(True))
    days = [dt.date(2026, 7, 30), dt.date(2026, 9, 30)]   # 1 day and 63 days after the last auction
    with caplog.at_level(logging.WARNING):
        out = download.fetch_tbill(Store(tmp_path), urls=[], files=[str(p)], days=days)
    assert out["daily"][1] == 2
    assert "1 of 2 trading days" in caplog.text


def test_wss_rates_skips_no_auction_week():
    import io
    rows = [["5. Ratios and Rates", None, None], ["Item/Week Ended", 2026, None],
            [None, "Oct. 16", "Oct. 23"], ["91-Day Treasury Bill (Primary) Yield", 5.73, ".."]]
    buf = io.BytesIO(); pd.DataFrame(rows).to_excel(buf, header=False, index=False)
    df = tbill.parse(buf.getvalue(), "5T.XLSX")
    assert list(df["auction_date"]) == [dt.date(2026, 10, 14)]


def test_load_flags_muhurat_session(tmp_path):
    from sttdata.store import load
    for d in ("20251020", "20251021"):
        p = tmp_path / "clean" / "fo" / "2025" / f"fo_{d}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"trade_date": [f"{d[:4]}-{d[4:6]}-{d[6:]}"], "symbol": ["NIFTY"]}).to_csv(p, index=False)
    df = load("fo", "2025-10-20", "2025-10-21", root=tmp_path).set_index("symbol")
    got = dict(zip(df["trade_date"].dt.date.astype(str), df["session_type"]))
    assert got == {"2025-10-20": "regular", "2025-10-21": "muhurat"}
