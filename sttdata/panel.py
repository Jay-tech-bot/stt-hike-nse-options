"""Study panel for the STT-hike study, built from the tidy daily files in data/clean.

Three tables, written to data/processed/ (never committed):

options_panel.csv.gz   one row per traded option contract per day (contracts > 0)
underlying_day.csv.gz  one row per underlying (index or stock) per day
market_day.csv.gz      one row per trading day, whole market
panel_meta.json        the settings used, row counts, IV solve outcomes, forward sources

Method notes (also in the README):
* Implied volatility: Black-76 on the option's settle price, off a forward F for the same
  expiry, discounted at r = ln(1 + y) with y the 91-day T-bill yield carried to that day.
  F is the same-expiry future's settle price when that future exists ("future"); otherwise
  the put-call-parity forward from the chain, F = K + e^{rT}(C - P), median over the (up to)
  five strikes nearest the money with both legs traded ("parity"); otherwise no IV.
  T = calendar days to expiry / 365. Expiry-day rows (T = 0) get no IV.
* Spreads from daily prices (no tick data), each using the contract's previous trading day:
  Corwin-Schultz (2012) high-low estimator, negatives set to 0; Abdi-Ranaldo (2017)
  close-high-low estimator, negatives set to 0; Amihud illiquidity = |log settle change|
  per Rs crore of premium traded. Rows whose contract did not trade the previous trading
  day get blanks.
* Premium traded = TtlTrfVal - strike x quantity: NSE's option turnover is notional
  (strike + premium) x quantity, checked on 3 Aug 2026 rows.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import session_type

log = logging.getLogger(__name__)

INDEX_NAMES = {   # option symbol -> name in NSE's daily index file
    "NIFTY": "NIFTY 50",
    "BANKNIFTY": "NIFTY BANK",
    "FINNIFTY": "NIFTY FINANCIAL SERVICES",
    "MIDCPNIFTY": "NIFTY MIDCAP SELECT",
    "NIFTYNXT50": "NIFTY NEXT 50",
    "NIFTYFPI": "NIFTY INDIA FPI 150",
}


@dataclasses.dataclass
class PanelConfig:
    pre_start: dt.date = dt.date(2025, 7, 1)
    pre_end: dt.date = dt.date(2026, 1, 31)
    post_start: dt.date = dt.date(2026, 4, 1)
    post_end: dt.date = dt.date(2026, 12, 16)
    atm_target_days: int = 30          # constant-maturity ATM IV horizon
    atm_min_days: int = 3              # expiries closer than this are left out of ATM IV
    parity_strikes: int = 5            # strikes used for the parity forward
    rv_window: int = 21                # trading days for realised volatility

    def period(self, d: dt.date) -> str:
        if self.pre_start <= d <= self.pre_end:
            return "pre"
        if self.pre_end < d < self.post_start:
            return "gap"
        if self.post_start <= d <= self.post_end:
            return "post"
        return "outside"


# ---------------------------------------------------------------- Black-76
_SQRT2 = np.sqrt(2.0)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF, Abramowitz-Stegun 7.1.26 for erf (abs error < 1.5e-7);
    numpy only, because scipy does not load in this environment."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / _SQRT2
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def black76(F, K, T, r, sigma, is_call):
    F, K, T, r, sigma = (np.asarray(a, dtype=float) for a in (F, K, T, r, sigma))
    vs = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * vs * vs) / vs
    d2 = d1 - vs
    df = np.exp(-r * T)
    call = df * (F * norm_cdf(d1) - K * norm_cdf(d2))
    put = df * (K * norm_cdf(-d2) - F * norm_cdf(-d1))
    return np.where(is_call, call, put)


IV_STATUSES = ("ok", "no_forward", "expiry_day", "price_nonpos", "below_intrinsic",
               "above_upper", "at_bound")


def implied_vol(price, F, K, T, r, is_call, lo=1e-4, hi=5.0, iters=80):
    """Vectorised bisection. Returns (iv, status) arrays; iv is NaN unless status == 'ok'."""
    price, F, K, T, r = (np.asarray(a, dtype=float) for a in (price, F, K, T, r))
    is_call = np.asarray(is_call, dtype=bool)
    n = price.shape[0]
    status = np.full(n, "ok", dtype=object)
    df = np.exp(-r * np.where(T > 0, T, 0))
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = df * np.where(is_call, F, K)
    status[~np.isfinite(F) | (F <= 0)] = "no_forward"
    status[(status == "ok") & ~(T > 0)] = "expiry_day"
    status[(status == "ok") & ~(price > 0)] = "price_nonpos"
    status[(status == "ok") & (price < intrinsic - 1e-9)] = "below_intrinsic"
    status[(status == "ok") & (price >= upper)] = "above_upper"
    go = status == "ok"
    iv = np.full(n, np.nan)
    if go.any():
        a = np.full(go.sum(), lo)
        b = np.full(go.sum(), hi)
        p, f, k, t, rr, c = price[go], F[go], K[go], T[go], r[go], is_call[go]
        for _ in range(iters):
            m = 0.5 * (a + b)
            high = black76(f, k, t, rr, m, c) > p
            b = np.where(high, m, b)
            a = np.where(high, a, m)
        sol = 0.5 * (a + b)
        bad = (sol <= lo * 1.001) | (sol >= hi * 0.999)
        sub = np.where(bad, "at_bound", "ok")
        status[np.flatnonzero(go)] = sub
        iv[np.flatnonzero(go)] = np.where(bad, np.nan, sol)
    return iv, status


# ---------------------------------------------------------------- spread estimators
def corwin_schultz(h0, l0, h1, l1):
    """Two-day high-low spread (Corwin & Schultz 2012), negatives set to 0."""
    k = 3 - 2 * np.sqrt(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.log(h0 / l0) ** 2 + np.log(h1 / l1) ** 2
        gamma = np.log(np.maximum(h0, h1) / np.minimum(l0, l1)) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return np.where(np.isfinite(s), np.maximum(s, 0), np.nan)


def abdi_ranaldo(c0, h0, l0, h1, l1):
    """Two-day close-high-low spread (Abdi & Ranaldo 2017), negatives set to 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c, e0, e1 = np.log(c0), (np.log(h0) + np.log(l0)) / 2, (np.log(h1) + np.log(l1)) / 2
        s2 = 4 * (c - e0) * (c - e1)
    return np.where(np.isfinite(s2), np.sqrt(np.maximum(s2, 0)), np.nan)


# ---------------------------------------------------------------- forwards
def forwards(fo: pd.DataFrame, r: float, n_strikes: int = 5) -> pd.DataFrame:
    """One forward per (symbol, expiry): same-expiry future settle, else parity forward."""
    fut = fo[fo["instrument"].str.startswith("FUT")]
    out = fut.groupby(["symbol", "expiry"], as_index=False)["settle"].first().rename(columns={"settle": "forward"})
    out = out[out["forward"] > 0]
    out["forward_src"] = "future"
    opt = fo[fo["instrument"].str.startswith("OPT") & (fo["contracts"].fillna(0) > 0) & (fo["settle"] > 0)]
    pair = pd.DataFrame()
    if len(opt):
        pair = opt.pivot_table(index=["symbol", "expiry", "strike"], columns="option_type", values="settle",
                               aggfunc="first")
        pair = pair.dropna(subset=["CE", "PE"]) if {"CE", "PE"} <= set(pair.columns) else pd.DataFrame()
    rows = []
    if len(pair):
        pair = pair.reset_index()
        pair["T"] = (pd.to_datetime(pair["expiry"]) - pd.to_datetime(fo["trade_date"].iat[0])).dt.days / 365
        pair = pair[pair["T"] > 0]
        pair["fk"] = pair["strike"] + np.exp(r * pair["T"]) * (pair["CE"] - pair["PE"])
        pair["gap"] = (pair["CE"] - pair["PE"]).abs()
        have = set(map(tuple, out[["symbol", "expiry"]].values))
        for (s, e), g in pair.groupby(["symbol", "expiry"]):
            if (s, e) in have:
                continue
            rows.append({"symbol": s, "expiry": e, "forward": float(g.nsmallest(n_strikes, "gap")["fk"].median()),
                         "forward_src": "parity"})
    if rows:
        out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    return out


# ---------------------------------------------------------------- one day
OPT_KEY = ["symbol", "expiry", "strike", "option_type"]
OPT_COLUMNS = [
    "trade_date", "period", "session_type", "kind", "instrument", "symbol", "expiry", "strike", "option_type",
    "dte", "T", "forward", "forward_src", "log_moneyness", "r",
    "open", "high", "low", "close", "settle", "underlying", "contracts", "volume", "premium_value_rs",
    "notional_value_rs", "oi", "chg_oi", "trades", "lot_size",
    "iv", "iv_status", "cs_spread", "ar_spread", "amihud",
]


def option_day(fo: pd.DataFrame, d: dt.date, r: float, cfg: PanelConfig, prev: pd.DataFrame | None):
    opt = fo[fo["instrument"].str.startswith("OPT") & (fo["contracts"].fillna(0) > 0)].copy()
    fw = forwards(fo, r, cfg.parity_strikes)
    for c in ("open", "high", "low", "close", "settle", "underlying", "volume", "value_rs", "oi", "chg_oi",
              "trades", "lot_size"):
        if c not in opt.columns:
            opt[c] = np.nan
    opt = opt.merge(fw, on=["symbol", "expiry"], how="left")
    opt["dte"] = (pd.to_datetime(opt["expiry"]) - pd.Timestamp(d)).dt.days
    opt["T"] = opt["dte"] / 365
    opt["r"] = r
    with np.errstate(divide="ignore", invalid="ignore"):
        opt["log_moneyness"] = np.log(opt["strike"] / opt["forward"])
    iv, st = implied_vol(opt["settle"].values, opt["forward"].values, opt["strike"].values, opt["T"].values,
                         np.full(len(opt), r), (opt["option_type"] == "CE").values)
    opt["iv"], opt["iv_status"] = iv, st
    opt["notional_value_rs"] = opt["value_rs"]
    opt["premium_value_rs"] = opt["value_rs"] - opt["strike"] * opt["volume"]
    opt["kind"] = np.where(opt["instrument"] == "OPTIDX", "index", "stock")
    opt["trade_date"] = d
    opt["period"] = cfg.period(d)
    opt["session_type"] = session_type(d)
    if prev is not None and len(prev):
        p = prev[OPT_KEY + ["high", "low", "close", "settle"]].rename(
            columns={"high": "h0", "low": "l0", "close": "c0", "settle": "s0"})
        opt = opt.merge(p, on=OPT_KEY, how="left")
    else:
        for c in ("h0", "l0", "c0", "s0"):
            opt[c] = np.nan
    ok = (opt["h0"] > 0) & (opt["l0"] > 0) & (opt["high"] > 0) & (opt["low"] > 0)
    opt["cs_spread"] = np.where(ok, corwin_schultz(opt["h0"], opt["l0"], opt["high"], opt["low"]), np.nan)
    opt["ar_spread"] = np.where(ok & (opt["c0"] > 0),
                                abdi_ranaldo(opt["c0"], opt["h0"], opt["l0"], opt["high"], opt["low"]), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.abs(np.log(opt["settle"] / opt["s0"]))
        opt["amihud"] = np.where((opt["s0"] > 0) & (opt["premium_value_rs"] > 0),
                                 ret / (opt["premium_value_rs"] / 1e7), np.nan)
    return opt[OPT_COLUMNS], fw


def atm_iv(opt: pd.DataFrame, cfg: PanelConfig) -> pd.DataFrame:
    """Constant-maturity ATM IV per symbol: average CE/PE IV at the strike nearest the forward,
    per expiry, then linear in total variance to the target horizon."""
    o = opt[(opt["iv_status"] == "ok") & (opt["dte"] >= cfg.atm_min_days)].copy()
    if o.empty:
        return pd.DataFrame(columns=["symbol", "atm_iv_30d", "atm_iv_flag"])
    o["dist"] = (o["strike"] - o["forward"]).abs()
    near = o[o["dist"] == o.groupby(["symbol", "expiry"])["dist"].transform("min")]
    e = near.groupby(["symbol", "expiry"], as_index=False).agg(iv=("iv", "mean"), T=("T", "first"))
    tgt = cfg.atm_target_days / 365
    rows = []
    for s, g in e.sort_values("T").groupby("symbol"):
        Ts, ivs = g["T"].values, g["iv"].values
        below, above = Ts[Ts <= tgt], Ts[Ts >= tgt]
        if len(below) and len(above):
            i, j = np.flatnonzero(Ts <= tgt)[-1], np.flatnonzero(Ts >= tgt)[0]
            if i == j:
                v, flag = ivs[i], "exact"
            else:
                w = ivs[i] ** 2 * Ts[i] + (ivs[j] ** 2 * Ts[j] - ivs[i] ** 2 * Ts[i]) * (tgt - Ts[i]) / (Ts[j] - Ts[i])
                v, flag = np.sqrt(max(w, 0) / tgt), "interpolated"
        else:
            k = int(np.argmin(np.abs(Ts - tgt)))
            v, flag = ivs[k], "nearest_expiry"
        rows.append({"symbol": s, "atm_iv_30d": v, "atm_iv_flag": flag})
    return pd.DataFrame(rows)


def underlying_day(fo, cm, idx, opt, fw, d, r, cfg) -> pd.DataFrame:
    o = opt.assign(is_ce=opt["option_type"] == "CE")
    g = o.groupby("symbol")
    u = pd.DataFrame({
        "kind": g["kind"].first(),
        "opt_contracts": g["contracts"].sum(),
        "opt_contracts_ce": o[o.is_ce].groupby("symbol")["contracts"].sum(),
        "opt_contracts_pe": o[~o.is_ce].groupby("symbol")["contracts"].sum(),
        "opt_premium_value_rs": g["premium_value_rs"].sum(),
        "opt_notional_value_rs": g["notional_value_rs"].sum(),
        "opt_oi_traded": g["oi"].sum(),
        "opt_trades": g["trades"].sum(),
        "n_options_traded": g.size(),
        "n_iv_ok": g["iv_status"].apply(lambda s: int((s == "ok").sum())),
        "cs_spread_med": g["cs_spread"].median(),
        "ar_spread_med": g["ar_spread"].median(),
        "amihud_med": g["amihud"].median(),
    })
    allopt = fo[fo["instrument"].str.startswith("OPT")]
    oi = allopt.groupby(["symbol", "option_type"])["oi"].sum().unstack()
    u["opt_oi_ce"] = oi.get("CE")
    u["opt_oi_pe"] = oi.get("PE")
    fut = fo[fo["instrument"].str.startswith("FUT")]
    fg = fut.groupby("symbol")
    u = u.join(pd.DataFrame({"fut_contracts": fg["contracts"].sum(), "fut_value_rs": fg["value_rs"].sum(),
                             "fut_oi": fg["oi"].sum()}), how="outer")
    front = fut[fut["expiry"] >= d].sort_values("expiry").groupby("symbol")["settle"].first()
    u["fut_front_settle"] = front
    is_idx = fo.groupby("symbol")["instrument"].first().str.endswith("IDX")
    u["kind"] = np.where(is_idx.reindex(u.index).fillna(False), "index", "stock")
    with np.errstate(divide="ignore", invalid="ignore"):
        u["pcr_volume"] = u["opt_contracts_pe"] / u["opt_contracts_ce"]
        u["pcr_oi"] = u["opt_oi_pe"] / u["opt_oi_ce"]
    eq = cm[cm["series"] == "EQ"].groupby("symbol")[["close", "volume", "value_rs"]].first()
    u["cash_volume"] = eq["volume"].reindex(u.index)
    u["cash_value_rs"] = eq["value_rs"].reindex(u.index)
    close = eq["close"].reindex(u.index)
    if idx is not None and len(idx):
        ic = idx.set_index("index_name")["close"]
        for s, name in INDEX_NAMES.items():
            if s in u.index and name in ic.index:
                close.loc[s] = ic[name]
    u["underlying_close"] = close
    u = u.join(atm_iv(opt, cfg).set_index("symbol"), how="left")
    u = u.reset_index().rename(columns={"index": "symbol"})
    u.insert(0, "trade_date", d)
    u["r"] = r
    u["period"] = cfg.period(d)
    u["session_type"] = session_type(d)
    return u


# ---------------------------------------------------------------- driver
def _read(p: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(p, low_memory=False, **kw) if p.exists() else pd.DataFrame()


def build(root: str | Path = "data", cfg: PanelConfig | None = None) -> dict:
    cfg = cfg or PanelConfig()
    root = Path(root)
    out_dir = root / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    tb = _read(root / "clean" / "series" / "tbill91_daily.csv")
    if tb.empty:
        raise SystemExit("no T-bill series; run `python -m sttdata tbill` first")
    rmap = {dt.date.fromisoformat(a): float(np.log1p(y / 100)) for a, y in zip(tb["trade_date"], tb["yield_pct"])}
    days = sorted(dt.datetime.strptime(p.name[3:11], "%Y%m%d").date()
                  for p in (root / "clean" / "fo").glob("*/fo_*.csv*"))
    days = [d for d in days if cfg.pre_start <= d <= cfg.post_end]
    meta = {"config": {k: str(v) for k, v in dataclasses.asdict(cfg).items()}, "days": len(days),
            "iv_status": {s: 0 for s in IV_STATUSES}, "forward_src": {}, "rows": {}, "no_rate_days": []}
    opt_path = out_dir / "options_panel.csv.gz"
    prev, udays, n_opt, cash_total = None, [], 0, {}
    with gzip.open(opt_path, "wt", newline="") as fh:
        for i, d in enumerate(days):
            fo = _read(root / "clean" / "fo" / str(d.year) / f"fo_{d:%Y%m%d}.csv.gz")
            cm = _read(root / "clean" / "cm" / str(d.year) / f"cm_{d:%Y%m%d}.csv.gz")
            idx = _read(root / "clean" / "indices" / str(d.year) / f"indices_{d:%Y%m%d}.csv.gz")
            for c in ("trade_date", "expiry"):
                if c in fo.columns:
                    fo[c] = pd.to_datetime(fo[c]).dt.date
            r = rmap.get(d)
            if r is None:
                meta["no_rate_days"].append(str(d))
                r = float("nan")
            opt, fw = option_day(fo, d, r, cfg, prev)
            opt.to_csv(fh, header=(i == 0), index=False, float_format="%.8g")
            n_opt += len(opt)
            for s, c in opt["iv_status"].value_counts().items():
                meta["iv_status"][s] = meta["iv_status"].get(s, 0) + int(c)
            for s, c in fw["forward_src"].value_counts().items():
                meta["forward_src"][s] = meta["forward_src"].get(s, 0) + int(c)
            udays.append(underlying_day(fo, cm, idx, opt, fw, d, r, cfg))
            cash_total[d] = float(cm.loc[cm["series"] == "EQ", "value_rs"].sum()) if len(cm) else np.nan
            if session_type(d) == "regular":   # a special session is never the "previous day" for spreads
                prev = opt
            if (i + 1) % 50 == 0:
                log.info("panel: %d/%d days, %d option rows", i + 1, len(days), n_opt)
    u = pd.concat(udays, ignore_index=True).sort_values(["symbol", "trade_date"])
    u["ret"] = np.log(u["underlying_close"] / u.groupby("symbol")["underlying_close"].shift(1))
    u["rv"] = u.groupby("symbol")["ret"].transform(
        lambda s: s.rolling(cfg.rv_window, min_periods=cfg.rv_window).std() * np.sqrt(252))
    vix = _read(root / "clean" / "series" / "india_vix.csv")
    if len(vix):
        vix["trade_date"] = pd.to_datetime(vix["trade_date"]).dt.date
        u = u.merge(vix[["trade_date", "close"]].rename(columns={"close": "india_vix"}), on="trade_date", how="left")
    u = u.sort_values(["trade_date", "symbol"])
    u.to_csv(out_dir / "underlying_day.csv.gz", index=False, float_format="%.8g")
    m = market_day(u, cash_total)
    m.to_csv(out_dir / "market_day.csv.gz", index=False, float_format="%.8g")
    meta["rows"] = {"options_panel": n_opt, "underlying_day": len(u), "market_day": len(m)}
    (out_dir / "panel_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def market_day(u: pd.DataFrame, cash_total: dict | None = None) -> pd.DataFrame:
    """Whole-market totals per day, split index / stock where it applies."""
    cols = ["opt_contracts", "opt_premium_value_rs", "opt_notional_value_rs", "fut_contracts", "fut_value_rs"]
    p = u.pivot_table(index="trade_date", columns="kind", values=cols, aggfunc="sum")
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p["cash_value_rs_fo_stocks"] = u[u["kind"] == "stock"].groupby("trade_date")["cash_value_rs"].sum()
    if cash_total:
        p["cash_value_rs_all_eq"] = pd.Series(cash_total)
    agg = {"r": ("r", "first"), "period": ("period", "first"), "session_type": ("session_type", "first"),
           "n_underlyings_traded": ("n_options_traded", lambda s: int((s > 0).sum()))}
    if "india_vix" in u.columns:
        agg["india_vix"] = ("india_vix", "first")
    first = u.groupby("trade_date").agg(**agg)
    nifty = u[u["symbol"] == "NIFTY"].set_index("trade_date")[["ret", "rv", "atm_iv_30d"]].add_prefix("nifty_")
    return p.join(first).join(nifty).reset_index()
