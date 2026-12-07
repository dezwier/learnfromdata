"""Dutch (RGS) charts of accounts, mapped onto the Belgian codes the reports expect.

reports.py and checks.py read meaning from Belgian (PCMN) account numbers: 6 costs, 7 income,
55 bank, 48 rekening courant, 400000 customers... A Dutch chart numbers accounts differently.
A mapping gives each account a role (proposed by the AI, confirmed by the user, stored per
user and company); MappedLedger then hands the reports each account under a Belgian-style code
`<prefix>~<own code>`, so every report and check works unchanged. `unmap` turns the codes in a
response back into the account's own code.
"""

from __future__ import annotations

import re
from datetime import date

SEP = "~"

# role -> (label shown to the user, Belgian code or prefix it is reported under)
_ROLES: dict[str, tuple[str, str]] = {
    "revenue": ("Revenue (sales)", "700"),
    "other_income": ("Other income (interest, benefits in kind, other)", "740"),
    "purchases": ("Cost: purchases of goods and materials", "600"),
    "rent": ("Cost: rent and leasing", "610"),
    "office": ("Cost: office and supplies", "611"),
    "utilities": ("Cost: utilities and maintenance", "612"),
    "insurance": ("Cost: insurance", "613"),
    "transport": ("Cost: transport and travel", "614"),
    "car": ("Cost: company car (fuel, lease, maintenance)", "6149"),
    "advisors": ("Cost: accountant and advisors", "615"),
    "telecom": ("Cost: telecom, subscriptions and hospitality", "616"),
    "temp_staff": ("Cost: temporary staff", "617"),
    "director_pay": ("Cost: director's pay", "618"),
    "salaries": ("Cost: salaries and social charges", "620"),
    "depreciation": ("Cost: depreciation", "630"),
    "other_costs": ("Cost: other operating costs", "640"),
    "interest": ("Cost: interest and bank costs", "650"),
    "exceptional": ("Cost: exceptional costs", "660"),
    "corporate_tax": ("Corporate income tax (vennootschapsbelasting)", "670"),
    "appropriation": ("Profit appropriation (dividends, result carried forward)", "690"),
    "bank": ("Bank account", "550"),
    "rekening_courant": ("Rekening courant with the director", "489"),
    "customers": ("Customers (debiteuren)", "400000"),
    "suppliers": ("Suppliers (crediteuren)", "440000"),
    "suspense": ("Suspense: unknown or to be sorted (vraagposten)", "499900"),
    "balance": ("Other balance-sheet account", "1"),
}
ROLES = {key: label for key, (label, _) in _ROLES.items()}
# These are single accounts in the Belgian reports: every account with the role becomes that one.
EXACT = {"customers", "suppliers", "suspense"}


def code_for(code: str, role: str | None) -> str:
    prefix = _ROLES.get(role or "balance", _ROLES["balance"])[1]
    if role in EXACT:
        return prefix
    return f"{prefix}{SEP}{code}"


def own_code(code: str) -> str:
    return code.split(SEP, 1)[1] if SEP in code else code


class MappedLedger:
    """A ledger whose account codes follow the confirmed mapping of each company that has one
    (accounts missing from a mapping count as balance-sheet accounts)."""

    def __init__(self, inner, mappings: dict[str, dict[str, str]]):
        self.inner = inner
        self.mappings = mappings  # company -> code -> role
        self.platform = inner.platform
        self.can_upload = inner.can_upload

    def _code(self, company: str, code: str) -> str:
        mapping = self.mappings.get(company)
        return code_for(code, mapping.get(code)) if mapping else code

    def _name(self, company: str, code: str, name: str) -> str:
        # The reports find the rekening courant by its name as well as its number.
        role = self.mappings.get(company, {}).get(code)
        if role == "rekening_courant" and "rekening" not in name.lower() and "RC" not in name:
            return f"{name} (RC)"
        return name

    def companies(self) -> list[dict]:
        return self.inner.companies()

    def account_names(self, company: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for code, name in self.inner.account_names(company).items():
            out.setdefault(self._code(company, code), self._name(company, code, name))
        return out

    def balances(self, company: str, on: date) -> list[dict]:
        merged: dict[str, dict] = {}
        for row in self.inner.balances(company, on):
            code = self._code(company, row["code"])
            if code in merged:  # several accounts with an EXACT role: one Belgian account
                merged[code]["amount"] += row["amount"]
            else:
                merged[code] = {**row, "code": code, "name": self._name(company, row["code"], row["name"])}
        return list(merged.values())

    def lines(self, company: str, start: date, end: date) -> list[dict]:
        return [{**line, "account": self._code(company, line["account"])}
                for line in self.inner.lines(company, start, end)]

    def documents(self, company: str, kind: str, start: date, end: date) -> list[dict]:
        return self.inner.documents(company, kind, start, end)

    def open_items(self, company: str, kind: str) -> list[dict]:
        return self.inner.open_items(company, kind)

    def document_file(self, company: str, file: str) -> dict:
        return self.inner.document_file(company, file)

    def vat_returns(self, company: str, year: int) -> dict[int, str]:
        get = getattr(self.inner, "vat_returns", None)
        return get(company, year) if get else {}

    def payment_methods(self) -> list[dict]:
        return self.inner.payment_methods()

    def upload(self, company: str, name: str, data: bytes, amount: float, method: int, remarks: str) -> str:
        return self.inner.upload(company, name, data, amount, method, remarks)


_MAPPED = re.compile(r"\b\d+" + SEP + r"(\w+)")


def unmap(value):
    """Response data with every mapped account code back to the account's own code."""
    if isinstance(value, dict):
        return {k: unmap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unmap(v) for v in value]
    if isinstance(value, str) and SEP in value:
        return _MAPPED.sub(r"\1", value)
    return value
