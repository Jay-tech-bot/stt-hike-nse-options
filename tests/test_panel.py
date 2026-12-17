import datetime as dt
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sttdata import panel  # noqa: E402


def test_norm_cdf_accuracy():
    xs = np.linspace(-6, 6, 241)
    exact = np.array([0.5 * (1 + math.erf(x / math.sqrt(2))) for x in xs])
    assert np.max(np.abs(panel.norm_cdf(xs) - exact)) < 2e-7


def test_iv_round_trip_calls_and_puts():
    F, T, r = 25000.0, 20 / 365, 0.055
    K = np.array([23000, 24500, 25000, 25500, 27000] * 2, dtype=float)
    is_call = np.array([True] * 5 + [False] * 5)
    sig = np.array([0.22, 0.16, 0.14, 0.13, 0.18] * 2)
    px = panel.black76(F, K, T, r, sig, is_call)
    iv, st = panel.implied_vol(px, np.full(10, F), K, np.full(10, T), np.full(10, r), is_call)
    assert (st == "ok").all()
    assert np.max(np.abs(iv - sig)) < 1e-4


def test_iv_failure_reasons():
    iv, st = panel.implied_vol(np.array([5.0, 1.0, 0.0, 50.0, 30000.0]),
                               np.array([100.0, np.nan, 100.0, 200.0, 25000.0]),
                               np.array([100.0, 100.0, 100.0, 100.0, 25000.0]),
                               np.array([0.0, 0.1, 0.1, 0.1, 0.1]), np.full(5, 0.05), np.ones(5, bool))
    assert list(st) == ["expiry_day", "no_forward", "price_nonpos", "below_intrinsic", "above_upper"]
    assert np.isnan(iv).all()


def test_spread_estimators():
    # no price range on either day -> zero spread
    assert panel.corwin_schultz(np.array([10.0]), np.array([10.0]), np.array([10.0]), np.array([10.0]))[0] == 0
    # Abdi-Ranaldo: close at the high, both days' mid the same -> 2 * (log h - log mid)
    h, l = 101.0, 99.0
    eta = (math.log(h) + math.log(l)) / 2
    got = panel.abdi_ranaldo(np.array([h]), np.array([h]), np.array([l]), np.array([h]), np.array([l]))[0]
    assert abs(got - 2 * (math.log(h) - eta)) < 1e-12
    # Corwin-Schultz is finite and non-negative on ordinary ranges
    cs = panel.corwin_schultz(np.array([105.0]), np.array([100.0]), np.array([106.0]), np.array([101.0]))[0]
    assert cs >= 0 and np.isfinite(cs)


def _chain(d, F_fut, F_weekly, sigma, r, expiries):
    rows = []
    monthly, weekly = expiries
    rows.append(dict(trade_date=d, instrument="FUTIDX", symbol="NIFTY", expiry=monthly, strike=np.nan,
                     option_type=np.nan, open=F_fut, high=F_fut + 50, low=F_fut - 50, close=F_fut, settle=F_fut,
                     contracts=1000, volume=65000, value_rs=F_fut * 65000, oi=50000, chg_oi=0, trades=500, lot_size=65))
    for exp, F in ((monthly, F_fut), (weekly, F_weekly)):
        T = (exp - d).days / 365
        for K in (24500.0, 25000.0, 25500.0):
            for cp in ("CE", "PE"):
                px = float(panel.black76(F, K, T, r, sigma, cp == "CE"))
                rows.append(dict(trade_date=d, instrument="OPTIDX", symbol="NIFTY", expiry=exp, strike=K,
                                 option_type=cp, open=px, high=px * 1.1, low=px * 0.9, close=px, settle=px,
                                 contracts=100, volume=6500, value_rs=(K + px) * 6500, oi=1000, chg_oi=0,
                                 trades=50, lot_size=65))
    return pd.DataFrame(rows)


def test_build_end_to_end(tmp_path):
    r_y, sigma = 5.5, 0.15
    r = math.log1p(r_y / 100)
    days = [dt.date(2026, 1, 5), dt.date(2026, 1, 6)]
    exps = (dt.date(2026, 1, 27), dt.date(2026, 1, 13))      # weekly expiry has no future -> parity
    root = tmp_path / "data"
    for d in days:
        fo = _chain(d, 25100.0, 25050.0, sigma, r, exps)
        p = root / "clean" / "fo" / "2026" / f"fo_{d:%Y%m%d}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        fo.to_csv(p, index=False)
        cm = pd.DataFrame([dict(trade_date=d, symbol="RELIANCE", series="EQ", isin="x", open=1, high=1, low=1,
                                close=1, last=1, prev_close=1, volume=10, value_rs=10.0, trades=1, src_format="udiff")])
        p = root / "clean" / "cm" / "2026" / f"cm_{d:%Y%m%d}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        cm.to_csv(p, index=False)
        ix = pd.DataFrame([dict(trade_date=d, index_name="NIFTY 50", open=1, high=1, low=1, close=25000.0)])
        p = root / "clean" / "indices" / "2026" / f"indices_{d:%Y%m%d}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        ix.to_csv(p, index=False)
    s = root / "clean" / "series"
    s.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": [str(d) for d in days], "yield_pct": [r_y] * 2}).to_csv(s / "tbill91_daily.csv", index=False)
    pd.DataFrame({"trade_date": [str(d) for d in days], "open": 12, "high": 12, "low": 12, "close": [12.0, 12.5]}
                 ).to_csv(s / "india_vix.csv", index=False)

    meta = panel.build(root, panel.PanelConfig())
    out = root / "processed"
    o = pd.read_csv(out / "options_panel.csv.gz")
    assert meta["rows"]["options_panel"] == len(o) == 24
    assert (o["iv_status"] == "ok").all()
    assert np.max(np.abs(o["iv"] - sigma)) < 2e-4
    srcs = o.groupby("expiry")["forward_src"].first().to_dict()
    assert srcs == {"2026-01-13": "parity", "2026-01-27": "future"}
    assert abs(o.loc[o.expiry == "2026-01-13", "forward"].iat[0] - 25050.0) < 0.01
    # premium value = notional - strike x quantity
    assert np.allclose(o["premium_value_rs"], o["settle"] * o["volume"])
    # spreads only where the contract also traded the previous day
    day1, day2 = o[o.trade_date == "2026-01-05"], o[o.trade_date == "2026-01-06"]
    assert day1["cs_spread"].isna().all() and day2["cs_spread"].notna().all()
    assert set(o["period"]) == {"pre"}
    u = pd.read_csv(out / "underlying_day.csv.gz")
    n = u[u.symbol == "NIFTY"]
    assert len(n) == 2 and (n["opt_contracts"] == 1200).all() and (n["fut_contracts"] == 1000).all()
    assert np.allclose(n["atm_iv_30d"], sigma, atol=2e-4)
    assert (n["india_vix"].tolist() == [12.0, 12.5]) and n["underlying_close"].eq(25000.0).all()
    m = pd.read_csv(out / "market_day.csv.gz")
    assert len(m) == 2 and "opt_contracts_index" in m and m["cash_value_rs_all_eq"].eq(10.0).all()
    assert json.loads((out / "panel_meta.json").read_text())["iv_status"]["ok"] == 24


def test_periods():
    c = panel.PanelConfig()
    assert [c.period(dt.date(*x)) for x in [(2025, 7, 1), (2026, 2, 2), (2026, 4, 1), (2027, 1, 4)]] == \
        ["pre", "gap", "post", "outside"]
