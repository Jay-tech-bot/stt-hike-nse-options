"""Trading-day helpers. NSE holidays are discovered from missing files, with an
optional holiday list (one YYYY-MM-DD per line) to skip known holidays up front."""
from __future__ import annotations

import datetime as dt
from pathlib import Path


def parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def weekdays(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += dt.timedelta(days=1)


def load_holidays(path: str | None) -> set[dt.date]:
    if not path:
        return set()
    out = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.add(dt.date.fromisoformat(line))
    return out


def candidate_days(start: dt.date, end: dt.date, holidays: set[dt.date] | None = None):
    holidays = holidays or set()
    return [d for d in weekdays(start, end) if d not in holidays]


# Days that traded but are not normal sessions. Data for them is kept and flagged, not dropped:
# `store.load()` adds a `session_type` column ("regular" or the label below).
# 21 Oct 2025 is on NSE's holiday list (Diwali Laxmi Pujan) but held the one-hour evening
# Muhurat trading session; NSE published full F&O and cash bhavcopies for it.
SPECIAL_SESSIONS: dict[dt.date, str] = {
    dt.date(2025, 10, 21): "muhurat",
}


def session_type(d: dt.date) -> str:
    return SPECIAL_SESSIONS.get(d, "regular")
