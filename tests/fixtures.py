"""Synthetic NSE / RBI files built from the published column layouts.

These are NOT real NSE files (this test machine cannot reach nseindia.com). They copy
the documented headers and value styles so the parsers and the download loop can be
tested offline. Run `python -m sttdata crosscheck` and a short real download on a
machine that can reach NSE to confirm against real files.
"""
from __future__ import annotations

import datetime as dt
import io
import zipfile

import pandas as pd

from sttdata import bhavcopy, indices
from sttdata.http import Response

LEGACY_FO_HDR = "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"
UDIFF_HDR = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
             "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
             "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
             "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4")
LEGACY_CM_HDR = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,"


def zipped(name: str, text: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, text)
    return b.getvalue()


def legacy_fo(d: dt.date) -> str:
    ts = f"{d:%d}-{bhavcopy.MON[d.month-1]}-{d.year}"
    rows = [
        f"FUTIDX,NIFTY,25-Jul-2024,0,XX,24300.5,24420,24210.1,24390.25,24390.25,250000,4573125.5,12500000,-50000,{ts},",
        f"OPTIDX,NIFTY,11-Jul-2024,24400,CE,120,180.5,95,150.25,150.25,1200000,2196000,8000000,150000,{ts},",
        f"OPTSTK,RELIANCE,25-Jul-2024,3200,PE,45,52,40,48.5,48.5,3500,28000.75,1750000,25000,{ts},",
        f"FUTSTK,RELIANCE,25-Jul-2024,0,XX,3150,3175,3140,3168.4,3168.4,42000,331716,61000000,250000,{ts},",
    ]
    return LEGACY_FO_HDR + "\n" + "\n".join(rows) + "\n"


def udiff_row(d, tp, sym, xpry, strike, opt, o, h, l, c, vol, val, oi, lot, und=""):
    return ",".join(map(str, [
        f"{d:%Y-%m-%d}", f"{d:%Y-%m-%d}", "FO", "NSE", tp, "35001", "", sym, "", xpry, xpry,
        strike, opt, f"{sym}{opt}", o, h, l, c, c, o, und, c, oi, "1000", vol, val, "4321", "F1", lot,
        "", "", "", "", ""]))


def udiff_fo(d: dt.date, big_volume: bool = False) -> str:
    vol = "12345678901234567" if big_volume else "90000000"   # 17-digit value tests the wider field
    rows = [
        udiff_row(d, "IDF", "NIFTY", "2026-05-26", "", "", 24300.5, 24420, 24210.1, 24390.25, 3750000, 91462500000.0, 12500000, 75, 24380.1),
        udiff_row(d, "IDO", "NIFTY", "2026-05-12", "24400.0", "CE", 120, 180.5, 95, 150.25, vol, 13522500000.0, 8000000, 75, 24380.1),
        udiff_row(d, "STO", "RELIANCE", "2026-05-26", "3200.0", "PE", 45, 52, 40, 48.5, 1750000, 84875000.0, 1750000, 500, 3168.4),
        udiff_row(d, "STF", "RELIANCE", "2026-05-26", "", "", 3150, 3175, 3140, 3168.4, 21000000, 66534000000.0, 61000000, 500, 3168.4),
    ]
    return UDIFF_HDR + "\n" + "\n".join(rows) + "\n"


def legacy_cm(d: dt.date) -> str:
    ts = f"{d:%d}-{bhavcopy.MON[d.month-1]}-{d.year}"
    return LEGACY_CM_HDR + "\n" + "\n".join([
        f"RELIANCE,EQ,3150,3175,3140,3168.4,3169,3145.2,5600000,17742600000,{ts},210000,INE002A01018,",
        f"TCS,EQ,4010,4060,3990,4051.5,4050,4002.1,1900000,7697850000,{ts},98000,INE467B01029,",
    ]) + "\n"


def udiff_cm(d: dt.date) -> str:
    def r(sym, isin, o, h, l, c, v, val):
        return ",".join(map(str, [f"{d:%Y-%m-%d}", f"{d:%Y-%m-%d}", "CM", "NSE", "STK", "2885", isin, sym, "EQ",
                                  "", "", "", "", sym, o, h, l, c, c, o, "", c, "", "", v, val, "210000", "F1", "1",
                                  "", "", "", "", ""]))
    return UDIFF_HDR + "\n" + r("RELIANCE", "INE002A01018", 1410, 1425, 1402, 1418.2, 9800000, 13898360000.0) + "\n" \
        + r("TCS", "INE467B01029", 3300, 3335, 3290, 3321.5, 2100000, 6975150000.0) + "\n"


def ind_close_all(d: dt.date) -> str:
    dd = f"{d:%d-%m-%Y}"
    return ('"Index Name","Index Date","Open Index Value","High Index Value","Low Index Value","Closing Index Value",'
            '"Points Change","Change(%)","Volume","Turnover (Rs. Cr.)","P/E","P/B","Div Yield"\n'
            f'"Nifty 50","{dd}","24300.50","24420.00","24210.10","24390.25","85.30","0.35","312345678","31234.56","22.1","3.6","1.25"\n'
            f'"Nifty Bank","{dd}","52100.00","52400.00","51900.00","52300.75","120.00","0.23","123456789","11234.56","15.2","2.4","0.80"\n'
            f'"India VIX","{dd}","13.2500","13.9000","12.8000","13.4200","0.17","1.28","-","-","-","-","-"\n')


HTML_404 = b"<!DOCTYPE html><html><body>Resource not found</body></html>"


class FakeFetcher:
    """Serves fixture files by URL; anything unknown is a 404, like NSE on a holiday."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.calls = []

    def get(self, url, params=None):
        self.calls.append(url)
        if url in self.files:
            return Response(200, self.files[url], url)
        return Response(404, b"", url)

    def warm_up(self):
        pass


def url_for(seg, d, fmt):
    return next(u for f, u in bhavcopy.candidate_urls(seg, d) if f == fmt)


def index_url(d):
    return indices.candidate_urls(d)[0][1]


def rbi_table_xlsx() -> bytes:
    """Mimics the Handbook table: title rows, a two-row header, fiscal-year group rows, then auctions."""
    rows = [
        ["TABLE 217 : AUCTIONS OF 91-DAY GOVERNMENT OF INDIA TREASURY BILLS", None, None, None, None, None],
        ["(Amount in ₹ Crore)", None, None, None, None, None],
        ["Date of Auction", "Notified Amount", "Bids Received", "Bids Accepted", "Cut-off Price (₹)",
         "Implicit Yield at Cut-off Price (per cent)"],
        [1, 2, 3, 4, 5, 6],
        ["2024-25", None, None, None, None, None],
        [dt.datetime(2024, 7, 3), 6000, 21000.5, 6000, 98.3210, 6.7837],
        [dt.datetime(2024, 7, 10), 6000, 19000.0, 6000, 98.3300, 6.7451],
        ["2025-26", None, None, None, None, None],
        ["30-Jul-2025", 9000, 30000.0, 9000, 98.6720, 5.3989],
    ]
    b = io.BytesIO()
    pd.DataFrame(rows).to_excel(b, header=False, index=False)
    return b.getvalue()
