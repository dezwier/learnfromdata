"""A thin client for Enable Banking's API (https://enablebanking.com/docs/api/reference/).

Every call carries a JWT signed with the app's private key (RS256, `kid` = the application id).
The bank login itself happens on the bank's own pages: `start_auth` gives the address to send the
browser to, and `create_session` swaps the code it comes back with for a session and its accounts.

PSD2 lets an app read an account a few times a day on its own (KBC: about 4). A fetch the account
holder asked for (the page was opened, Refresh) does not count, if it says so: pass `psu` (the
browser's IP address and user agent) and the PSU headers go along.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime

import httpx
import jwt

API = os.getenv("ENABLEBANKING_API", "https://api.enablebanking.com")


class BankError(Exception):
    def __init__(self, message: str, status: int = 0, code: str = ""):
        super().__init__(message)
        self.status = status
        self.code = code

    @property
    def expired(self) -> bool:
        """The consent is gone (ended, revoked or expired): the account holder has to log in again."""
        return self.status in (401, 403) or self.code in (
            "EXPIRED_SESSION", "REVOKED_SESSION", "CLOSED_SESSION", "SESSION_DOES_NOT_EXIST", "UNAUTHORIZED_ACCESS")

    @property
    def rate_limited(self) -> bool:
        return self.status == 429 or self.code == "ASPSP_RATE_LIMIT_EXCEEDED"


@dataclass
class Psu:
    """The account holder at the screen: their browser's IP address and user agent."""

    ip: str
    user_agent: str

    def headers(self) -> dict:
        h = {"Psu-Ip-Address": self.ip, "Psu-User-Agent": self.user_agent[:250],
             "Psu-Accept": "application/json", "Psu-Accept-Language": "en"}
        return {k: v for k, v in h.items() if v}


def private_key() -> str:
    key = os.getenv("ENABLEBANKING_PRIVATE_KEY", "").strip()
    if key:
        return key.replace("\\n", "\n")
    path = os.getenv("ENABLEBANKING_PRIVATE_KEY_FILE", "").strip()
    if path and os.path.exists(path):
        with open(path) as f:
            return f.read()
    return ""


def app_id() -> str:
    return os.getenv("ENABLEBANKING_APP_ID", "").strip()


def configured() -> bool:
    return bool(app_id() and private_key())


def token(app: str, key: str, now: float | None = None) -> str:
    """The JWT Enable Banking wants on every call (at most 24 hours; one hour here)."""
    iat = int(now if now is not None else time.time())
    return jwt.encode(
        {"iss": "enablebanking.com", "aud": "api.enablebanking.com", "iat": iat, "exp": iat + 3600},
        key, algorithm="RS256", headers={"kid": app, "typ": "JWT"})


class EnableBanking:
    def __init__(self, app: str | None = None, key: str | None = None, transport: httpx.BaseTransport | None = None):
        self.app = app or app_id()
        self.key = key or private_key()
        if not (self.app and self.key):
            raise BankError("Enable Banking is not set up: ENABLEBANKING_APP_ID and ENABLEBANKING_PRIVATE_KEY")
        self.http = httpx.Client(base_url=API, timeout=60, transport=transport)

    def _call(self, method: str, path: str, psu: Psu | None = None, **kw) -> dict:
        headers = {"Authorization": f"Bearer {token(self.app, self.key)}"}
        if psu:
            headers.update(psu.headers())
        try:
            r = self.http.request(method, path, headers=headers, **kw)
        except httpx.HTTPError as exc:
            raise BankError(f"Enable Banking did not answer: {exc}") from exc
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = {}
            code = str(body.get("error") or body.get("code") or "")
            message = body.get("message") or body.get("detail") or r.text[:300] or r.reason_phrase
            raise BankError(f"{message} ({r.status_code}{', ' + code if code else ''})", r.status_code, code)
        return r.json() if r.content else {}

    # -- banks and login ------------------------------------------------------
    def aspsps(self, country: str = "BE") -> list[dict]:
        return self._call("GET", "/aspsps", params={"country": country, "psu_type": "personal"}).get("aspsps", [])

    def start_auth(self, aspsp: str, country: str, valid_until: datetime, redirect_url: str, state: str) -> dict:
        """Where to send the browser for the bank login. Answers {url, authorization_id, ...}."""
        return self._call("POST", "/auth", json={
            "access": {"valid_until": valid_until.isoformat()},
            "aspsp": {"name": aspsp, "country": country},
            "state": state,
            "redirect_url": redirect_url,
            "psu_type": "personal",
        })

    def create_session(self, code: str) -> dict:
        """The code the bank sent back, for a session: {session_id, accounts: [...], access, aspsp}."""
        return self._call("POST", "/sessions", json={"code": code})

    def session(self, session_id: str) -> dict:
        return self._call("GET", f"/sessions/{session_id}")

    def end_session(self, session_id: str) -> None:
        self._call("DELETE", f"/sessions/{session_id}")

    # -- accounts -------------------------------------------------------------
    def balances(self, uid: str, psu: Psu | None = None) -> list[dict]:
        return self._call("GET", f"/accounts/{uid}/balances", psu=psu).get("balances", [])

    def transactions(self, uid: str, date_from: str | None = None, psu: Psu | None = None,
                     longest: bool = False) -> list[dict]:
        """Every transaction since `date_from`, page after page. `longest`: as far back as the bank
        allows (right after the login many banks give the whole history, later only 90 days)."""
        params: dict = {}
        if date_from:
            params["date_from"] = date_from
        if longest:
            params["strategy"] = "longest"
        rows: list[dict] = []
        for _ in range(200):  # a guard: a bank that keeps answering a next page forever
            page = self._call("GET", f"/accounts/{uid}/transactions", psu=psu, params=params)
            rows += page.get("transactions") or []
            key = page.get("continuation_key")
            if not key:
                break
            params = {**params, "continuation_key": key}
        return rows
