"""The neutral layer: what every bookkeeping platform must give the app.

Reports, checks and the pages only use these shapes; each platform (Yuki, Exact Online, the
demo company) has an adapter that turns its own data into them. Amounts are in euro, debit
positive and credit negative, as in a general ledger.

    company       {id, name, start}               start: first day of the books, "YYYY-MM-DD"
    balance row   {code, name, amount}            per account at a date; income and cost
                                                  accounts (6/7) count from the start of that year
    line          {account, date, description, amount, contact, document, entry}
                                                  one booking line; `entry` groups the lines of
                                                  one booking, `document` links it to an invoice
    document      {id, kind, date, contact, subject, reference, amount, file}
                                                  kind: "sales" | "purchase"; file: what
                                                  document_file takes ("" when there is none)
    document file {name, data}                    the invoice as uploaded (PDF, photo, XML)
    open item     {document, due, open, contact, description, reference}
                                                  what is still to be paid on an invoice
    payment method {id, name}                     only for platforms that take uploads
    vat_returns   {quarter: "filed" | "draft"}    optional: platforms that know their VAT returns
"""

from __future__ import annotations

from datetime import date
from typing import Protocol


class LedgerError(RuntimeError):
    """A platform refused or failed a request; the message is shown to the user."""


class Ledger(Protocol):
    platform: str  # "yuki" | "exact" | "demo": names the platform in texts
    can_upload: bool

    def companies(self) -> list[dict]: ...

    def account_names(self, company: str) -> dict[str, str]: ...

    def balances(self, company: str, on: date) -> list[dict]: ...

    def lines(self, company: str, start: date, end: date) -> list[dict]: ...

    def documents(self, company: str, kind: str, start: date, end: date) -> list[dict]: ...

    def open_items(self, company: str, kind: str) -> list[dict]: ...

    def document_file(self, company: str, file: str) -> dict: ...

    def payment_methods(self) -> list[dict]: ...

    def upload(self, company: str, name: str, data: bytes, amount: float, method: int, remarks: str,
               kind: str = "purchase") -> str: ...


PLATFORM_NAMES = {"yuki": "Yuki", "exact": "Exact Online", "demo": "the demo books"}


def to_float(value) -> float:
    if value in (None, ""):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return 0.0
