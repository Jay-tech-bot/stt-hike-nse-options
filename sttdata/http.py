"""HTTP layer for NSE / RBI downloads.

NSE's archive host serves static files but rejects clients without a browser-like
User-Agent and throttles bursts, so every request goes through one session with
browser headers, a polite delay and a few retries. NSE's JSON API (used only as a
fallback for India VIX) also needs cookies, which `warm_up()` collects.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": UA,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


@dataclass
class Response:
    status: int          # HTTP status, or 0 on a network error
    content: bytes
    url: str
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == 200 and len(self.content) > 0


class Fetcher:
    """Thin wrapper around requests.Session. Tests replace it with a fake."""

    def __init__(self, delay: float = 0.6, retries: int = 3, timeout: float = 30.0):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.delay = delay
        self.retries = retries
        self.timeout = timeout
        self._last = 0.0
        self._warm = False

    def _pace(self) -> None:
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def warm_up(self) -> None:
        """Visit the NSE home page once so the session holds the cookies the API wants."""
        if self._warm:
            return
        try:
            self._pace()
            self.session.get("https://www.nseindia.com/", timeout=self.timeout)
        except requests.RequestException:
            pass
        self._warm = True

    def get(self, url: str, params: dict | None = None) -> Response:
        last_err = ""
        for attempt in range(self.retries):
            self._pace()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:  # network problem: retry
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(3 * (attempt + 1))
                continue
            return Response(r.status_code, r.content, r.url)
        return Response(0, b"", url, last_err)
