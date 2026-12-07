"""Exact Online behind the neutral interface (ledger.py). Read-only.

Every country is its own Exact Online site (start.exactonline.be, .nl, ...), with its own app
registration: set EXACT_BE_CLIENT_ID / EXACT_BE_CLIENT_SECRET (and _NL_ for the Netherlands).
Users connect with OAuth (authorization code). Access tokens last 10 minutes; each refresh hands
out a new refresh token and voids the old one, so `on_tokens` must store it. Exact asks for one
call at a time per user, so calls are serialised.

Booking lines, invoices and open items are linked by "<journal>-<entry number>".
"""

from __future__ import annotations

import os
import re
import threading
import time
from datetime import date, datetime, timezone
from typing import Callable
from urllib.parse import urlencode

import httpx

from .ledger import LedgerError, to_float

_GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
HOSTS = {"be": "https://start.exactonline.be", "nl": "https://start.exactonline.nl"}


class ExactError(LedgerError):
    pass


def credentials(region: str) -> tuple[str, str] | None:
    """The app registration for that country's Exact Online site, if configured."""
    cid = os.getenv(f"EXACT_{region.upper()}_CLIENT_ID", "").strip()
    secret = os.getenv(f"EXACT_{region.upper()}_CLIENT_SECRET", "").strip()
    return (cid, secret) if cid and secret else None


def regions() -> list[str]:
    return [r for r in HOSTS if credentials(r)]


def authorize_url(region: str, state: str, redirect_uri: str) -> str:
    cid, _ = credentials(region) or ("", "")
    query = urlencode({
        "client_id": cid, "redirect_uri": redirect_uri, "response_type": "code", "state": state, "force_login": "0",
    })
    return f"{HOSTS[region]}/api/oauth2/auth?{query}"


def _tokens(body: dict, now: float) -> dict:
    if "access_token" not in body:
        if body.get("error") == "invalid_grant":  # refresh token used or unused for 30 days
            raise ExactError("the sign-in expired: disconnect and connect again")
        raise ExactError(body.get("error_description") or body.get("error") or "no access token")
    return {
        "access_token": body["access_token"],
        "refresh_token": body["refresh_token"],
        "expires": now + int(body.get("expires_in") or 600),
    }


def _token_request(region: str, form: dict, transport: httpx.BaseTransport | None) -> dict:
    cid, secret = credentials(region) or ("", "")
    try:
        with httpx.Client(timeout=30, transport=transport) as http:
            res = http.post(f"{HOSTS[region]}/api/oauth2/token", data={**form, "client_id": cid, "client_secret": secret})
    except httpx.HTTPError as exc:
        raise ExactError(f"could not reach Exact Online ({type(exc).__name__})") from exc
    try:
        body = res.json()
    except ValueError:
        body = {"error": f"HTTP {res.status_code}"}
    return _tokens(body, time.time())


def exchange_code(region: str, code: str, redirect_uri: str, transport: httpx.BaseTransport | None = None) -> dict:
    return _token_request(region, {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri}, transport)


def _odata_date(value) -> str:
    """'/Date(1609459200000)/' -> '2021-01-01'."""
    m = re.search(r"/Date\((-?\d+)", str(value or ""))
    if not m:
        return str(value or "")[:10]
    return datetime.fromtimestamp(int(m.group(1)) / 1000, tz=timezone.utc).date().isoformat()


class ExactClient:
    """Thin REST client: OAuth refresh, one call at a time, follows OData paging."""

    def __init__(
        self,
        region: str,
        tokens: dict,
        on_tokens: Callable[[dict], None],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if region not in HOSTS:
            raise ValueError("Region must be be or nl")
        self.region = region
        self.tokens = dict(tokens)
        self.on_tokens = on_tokens
        self.transport = transport
        self._http = httpx.Client(base_url=HOSTS[region], timeout=60, transport=transport)
        self._lock = threading.Lock()

    def _access_token(self, force: bool = False) -> str:
        if force or time.time() > self.tokens.get("expires", 0) - 30:
            self.tokens = _token_request(
                self.region, {"grant_type": "refresh_token", "refresh_token": self.tokens["refresh_token"]}, self.transport
            )
            self.on_tokens(self.tokens)
        return self.tokens["access_token"]

    def get(self, path: str, params: dict | None = None) -> list[dict]:
        rows: list[dict] = []
        url: str | None = path
        query = params
        with self._lock:
            while url:
                rows_page, url = self._page(url, query)
                rows.extend(rows_page)
                query = None  # the next link carries the query
        return rows

    def _page(self, url: str, params: dict | None) -> tuple[list[dict], str | None]:
        for attempt in range(2):
            headers = {"Accept": "application/json", "Authorization": f"Bearer {self._access_token(force=attempt > 0)}"}
            try:
                res = self._http.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                raise ExactError(f"could not be reached ({type(exc).__name__})") from exc
            if res.status_code == 401 and attempt == 0:
                continue
            if res.status_code >= 400:
                raise ExactError(f"HTTP {res.status_code}: {res.text[:200]}")
            d = res.json().get("d", {})
            if isinstance(d, list):
                return d, None
            return d.get("results", []), d.get("__next")
        raise ExactError("the sign-in was refused: disconnect and connect again")

    def download(self, url: str) -> bytes:
        """A file behind an attachment's Url (only on this Exact site: the token goes with it)."""
        if not url.startswith(HOSTS[self.region] + "/"):
            raise ExactError("the attachment is not on Exact Online")
        with self._lock:
            for attempt in range(2):
                headers = {"Authorization": f"Bearer {self._access_token(force=attempt > 0)}"}
                try:
                    res = self._http.get(url, headers=headers)
                except httpx.HTTPError as exc:
                    raise ExactError(f"could not be reached ({type(exc).__name__})") from exc
                if res.status_code == 401 and attempt == 0:
                    continue
                if res.status_code >= 400:
                    raise ExactError(f"HTTP {res.status_code} for the attachment")
                return res.content
        raise ExactError("the sign-in was refused: disconnect and connect again")


class ExactLedger:
    """Exact Online in the neutral shapes. Companies are Exact "divisions"."""

    platform = "exact"
    can_upload = False

    def __init__(self, client: ExactClient) -> None:
        self.client = client

    def _api(self, company: str, path: str, params: dict) -> list[dict]:
        return self.client.get(f"/api/v1/{company}/{path}", params)

    def companies(self) -> list[dict]:
        me = self.client.get("/api/v1/current/Me", {"$select": "CurrentDivision"})
        current = me[0]["CurrentDivision"] if me else None
        if current is None:
            return []
        divisions = self.client.get(f"/api/v1/{current}/system/Divisions", {"$select": "Code,Description"})
        out = []
        for d in divisions or [{"Code": current, "Description": ""}]:
            first = self._api(
                d["Code"], "financial/ReportingBalance",
                {"$select": "ReportingYear", "$orderby": "ReportingYear", "$top": "1"},
            )
            year = int(first[0]["ReportingYear"]) if first else date.today().year
            out.append({"id": str(d["Code"]), "name": d.get("Description", ""), "start": f"{year}-01-01"})
        return out

    def account_names(self, company: str) -> dict[str, str]:
        rows = self._api(company, "financial/GLAccounts", {"$select": "Code,Description"})
        return {str(r["Code"]).strip(): r.get("Description", "") for r in rows if r.get("Code")}

    def balances(self, company: str, on: date) -> list[dict]:
        """Sum of the reporting periods of that year up to `on` (period 0 is the opening balance).

        Assumes calendar-month periods, as most small companies have.
        """
        rows = self._api(company, "financial/ReportingBalance", {
            "$select": "GLAccountCode,GLAccountDescription,Amount",
            "$filter": f"ReportingYear eq {on.year} and ReportingPeriod le {on.month}",
        })
        totals: dict[str, list] = {}
        for r in rows:
            code = str(r.get("GLAccountCode") or "").strip()
            item = totals.setdefault(code, [r.get("GLAccountDescription", ""), 0.0])
            item[1] += to_float(r.get("Amount"))
        return [{"code": c, "name": n, "amount": round(a, 2)} for c, (n, a) in sorted(totals.items()) if abs(a) >= 0.005]

    def lines(self, company: str, start: date, end: date) -> list[dict]:
        rows = self._api(company, "bulk/Financial/TransactionLines", {
            "$select": "Date,GLAccountCode,Description,AmountDC,AccountName,EntryNumber,JournalCode",
            "$filter": f"Date ge datetime'{start.isoformat()}' and Date le datetime'{end.isoformat()}'",
        })
        out = []
        for r in rows:
            entry = f"{r.get('JournalCode', '')}-{r.get('EntryNumber', '')}"
            out.append({
                "account": str(r.get("GLAccountCode") or "").strip(),
                "date": _odata_date(r.get("Date")),
                "description": r.get("Description") or "",
                "amount": to_float(r.get("AmountDC")),
                "contact": r.get("AccountName") or "",
                "document": entry,
                "entry": entry,
            })
        return out

    def documents(self, company: str, kind: str, start: date, end: date) -> list[dict]:
        if kind == "sales":
            path, select, contact, ref = "salesentry/SalesEntries", "InvoiceNumber,CustomerName", "CustomerName", "InvoiceNumber"
        else:
            path, select, contact, ref = "purchaseentry/PurchaseEntries", "YourRef,SupplierName", "SupplierName", "YourRef"
        rows = self._api(company, path, {
            "$select": f"Journal,EntryNumber,EntryDate,AmountDC,Description,Document,{select}",
            "$filter": f"EntryDate ge datetime'{start.isoformat()}' and EntryDate le datetime'{end.isoformat()}'",
        })
        return [
            {
                "id": f"{r.get('Journal', '')}-{r.get('EntryNumber', '')}",
                "kind": kind,
                "date": _odata_date(r.get("EntryDate")),
                "contact": r.get(contact) or "",
                "subject": r.get("Description") or "",
                "reference": str(r.get(ref) or ""),
                "amount": to_float(r.get("AmountDC")),
                "file": str(r.get("Document") or ""),  # the Exact document holding the invoice file
            }
            for r in rows
        ]

    def document_file(self, company: str, file: str) -> dict:
        if not _GUID.fullmatch(file):
            raise ExactError("unknown document")
        found = self._api(company, "documents/DocumentAttachments", {
            "$select": "FileName,Url", "$filter": f"Document eq guid'{file}'",
        })
        if not found or not found[0].get("Url"):
            raise ExactError("this entry has no attached file")
        return {"name": found[0].get("FileName") or "", "data": self.client.download(found[0]["Url"])}

    def open_items(self, company: str, kind: str) -> list[dict]:
        path = "read/financial/ReceivablesList" if kind == "sales" else "read/financial/PayablesList"
        rows = self._api(company, path, {
            "$select": "AccountName,Amount,DueDate,InvoiceNumber,YourRef,Description,EntryNumber,JournalCode",
        })
        return [
            {
                "document": f"{r.get('JournalCode', '')}-{r.get('EntryNumber', '')}",
                "due": _odata_date(r.get("DueDate")),
                # The lists give what is still owed; the sign differs between the two lists.
                "open": abs(to_float(r.get("Amount"))),
                "contact": r.get("AccountName") or "",
                "description": r.get("Description") or "",
                "reference": str(r.get("YourRef") or r.get("InvoiceNumber") or ""),
            }
            for r in rows
        ]

    def payment_methods(self) -> list[dict]:
        return []

    def upload(self, *args, **kwargs) -> str:
        raise ExactError("uploads to Exact Online are not supported yet")
