"""A fictional company with the same shape of data as Yuki returns.

Shown to visitors who are not signed in, or have not connected Yuki yet. It answers the
same methods as YukiClient, so every page and check runs on it exactly as on real books.
All names and amounts are made up.
"""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache

from .yuki import PRIVATE_PAYMENT, YukiError

ADMIN_ID = "demo"
COMPANY = "Atelier Noord BV (demo)"
START = date(2021, 1, 1)

ACCOUNTS = {
    "400000": "Klanten",
    "440000": "Leveranciers",
    "488000": "RC Jan Peeters",
    "471000": "Uit te keren dividenden",
    "499900": "Rekening onbekend",
    "550000": "Demo Bank zichtrekening",
    "610000": "Huur kantoor",
    "613000": "Verzekeringen",
    "614000": "Leasing bedrijfswagen",
    "615000": "Erelonen boekhouder",
    "616000": "Telefoon en abonnementen",
    "618000": "Bezoldiging bestuurder",
    "640000": "Andere bedrijfskosten",
    "650000": "Bankkosten",
    "670000": "Vennootschapsbelasting",
    "700000": "Omzet",
    "740000": "Andere bedrijfsopbrengsten",
}
CUSTOMERS = ["Brightlane NV", "Meridian Labs", "Kortrijk Tools", "Studio Vaart", "Northfield BV"]
# supplier, account, amount, months it bills in, payment description
SUPPLIERS = [
    ("Kantoren Zuid", "610000", 1250.0, range(1, 13), "Doorlopende opdracht · HUUR KANTOOR"),
    ("Lease Vlaanderen", "614000", 845.0, range(1, 13), "Domiciliëring · LEASE VLAANDEREN"),
    ("Telco One", "616000", 79.0, range(1, 13), "Domiciliëring · TELCO ONE"),
    ("Cijfers & Co", "615000", 960.0, (3, 6, 9, 12), "Overschrijving · CIJFERS EN CO"),
    ("Polis Verzekeringen", "613000", 1420.0, (2,), "Overschrijving · POLIS VERZEKERINGEN"),
]


def _iso(d: date) -> str:
    return d.isoformat() + "T00:00:00"


class _Books:
    """Double-entry lines, documents and open items for every year since START."""

    def __init__(self, today: date) -> None:
        self.today = today
        self.lines: list[dict] = []
        self.docs: list[dict] = []
        self.open: dict[str, dict] = {}
        r = random.Random(2021)
        n = 0

        def book(d: date, desc: str, entries: list[tuple[str, float]], contact: str = "", doc: str = "") -> None:
            for code, amount in entries:
                self.lines.append({
                    "glAccountCode": code,
                    "transactionDate": _iso(d),
                    "description": desc,
                    "transactionAmount": f"{amount:.2f}",
                    "fullName": contact,
                    "documentID": doc,
                })

        def document(kind: str, d: date, contact: str, amount: float, subject: str) -> str:
            nonlocal n
            n += 1
            doc_id = f"demo-{n:05d}"
            prefix = "VF" if kind == "sales" else "IF"
            self.docs.append({
                "ID": doc_id,
                "TypeDescription": "Verkoopfactuur" if kind == "sales" else "Inkoopfactuur",
                "DocumentDate": _iso(d),
                "ContactName": contact,
                "Subject": subject,
                "Reference": f"{prefix}{d.year}-{n:04d}",
                "Amount": f"{amount:.2f}",
                "folder": 2 if kind == "sales" else 1,
            })
            return doc_id

        def unpaid(doc_id: str, d: date, due: date, contact: str, amount: float, subject: str, ref: str) -> None:
            self.open[doc_id] = {
                "DocumentID": doc_id, "DueDate": _iso(due), "OpenAmount": f"{amount:.2f}",
                "Contact": contact, "Description": subject, "Reference": ref,
            }

        month = START
        while month <= today:
            y, m = month.year, month.month
            growth = 1 + 0.12 * (y - START.year)
            # Sales: two or three invoices a month, paid about a month later.
            for i in range(2 + (m % 3 == 0)):
                d = month + timedelta(days=4 + i * 9)
                if d > today:
                    continue
                customer = CUSTOMERS[(m + i + y) % len(CUSTOMERS)]
                amount = round(r.uniform(3300, 5200) * growth, 2)
                subject = f"Consultancy {month:%B %Y}"
                doc = document("sales", d, customer, amount, subject)
                book(d, f"Factuur {customer}", [("400000", amount), ("700000", -amount)], customer, doc)
                paid = d + timedelta(days=r.choice((21, 28, 35, 44)))
                if paid <= today:
                    book(paid, f"Overschrijving te uwen gunste · {customer}", [("550000", amount), ("400000", -amount)], customer)
                else:
                    unpaid(doc, d, d + timedelta(days=30), customer, amount, subject, self.docs[-1]["Reference"])
            # Suppliers.
            for supplier, code, base, months, pay_desc in SUPPLIERS:
                if m not in months:
                    continue
                d = month + timedelta(days=1)
                if d > today:
                    continue
                amount = round(base * (1 + 0.03 * (y - START.year)), 2)
                subject = f"{ACCOUNTS[code]} {month:%m/%Y}"
                doc = document("purchase", d, supplier, amount, subject)
                book(d, f"Factuur {supplier}", [(code, amount), ("440000", -amount)], supplier, doc)
                paid = d + timedelta(days=2 if "opdracht" in pay_desc or "Domic" in pay_desc else 20)
                # The current year misses one rent payment: shows up under Checks.
                skip = supplier == "Kantoren Zuid" and y == today.year and m == max(1, today.month - 2)
                if paid <= today and not skip:
                    book(paid, f"{pay_desc} · {month:%m/%Y}", [("440000", amount), ("550000", -amount)], supplier)
                else:
                    unpaid(doc, d, d + timedelta(days=30), supplier, amount, subject, self.docs[-1]["Reference"])
            # Director pay, bank costs, a few receipts paid privately (via RC).
            d = month + timedelta(days=24)
            if d <= today:
                pay = round(4100 * growth, 2)
                book(d, "Doorlopende opdracht · LOON BESTUURDER", [("618000", pay), ("550000", -pay)], "Jan Peeters")
                book(d, "Bankkosten", [("650000", 11.5), ("550000", -11.5)])
                if m % 2:
                    spent = round(r.uniform(40, 260), 2)
                    book(d - timedelta(days=6), "Onkostennota Jan Peeters", [("640000", spent), ("488000", -spent)], "Jan Peeters")
            # Corporate tax and a yearly refund.
            if m == 9 and month + timedelta(days=14) <= today:
                book(month + timedelta(days=14), "FOD Financiën · Vennootschapsbelasting",
                     [("670000", round(2600 * growth, 2)), ("550000", -round(2600 * growth, 2))], "FOD Financiën")
            if m == 5 and y > START.year and month + timedelta(days=20) <= today:
                book(month + timedelta(days=20), "Overschrijving · DIVIDEND JAN PEETERS",
                     [("471000", 30000.0), ("550000", -30000.0)], "Jan Peeters")
            if m == 6 and month + timedelta(days=10) <= today:
                book(month + timedelta(days=10), "Subsidie opleiding", [("550000", 650.0), ("740000", -650.0)], "VLAIO")
            month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)

        # Recent things that need action, so the Checks tab has something to show.
        recent = today - timedelta(days=20)
        book(recent, "Betaling Bancontact · TANKSTATION E40", [("550000", -68.4), ("499900", 68.4)])
        book(recent - timedelta(days=9), "Overschrijving · ONBEKEND 2291", [("550000", -312.0), ("499900", 312.0)])
        dup_date = today - timedelta(days=50)
        for _ in range(2):  # the same invoice uploaded and booked twice
            doc = document("purchase", dup_date, "Druk & Zo", 214.75, "Visitekaartjes")
            book(dup_date, "Factuur Druk & Zo", [("640000", 214.75), ("440000", -214.75)], "Druk & Zo", doc)
            unpaid(doc, dup_date, dup_date + timedelta(days=30), "Druk & Zo", 214.75, "Visitekaartjes", "DZ 2026/118")
            self.docs[-1]["Reference"] = "DZ 2026/118" if _ == 0 else "DZ2026118"
        document("purchase", today - timedelta(days=3), "Koffie Corner", 38.6, "Klantenlunch")  # not booked yet

    # -- the YukiClient interface ---------------------------------------------------
    def balance(self, on: date) -> list[dict]:
        totals: dict[str, float] = defaultdict(float)
        for line in self.lines:
            d = date.fromisoformat(line["transactionDate"][:10])
            code = line["glAccountCode"]
            # Yuki gives P&L accounts from the start of the financial year, others since the start.
            if d <= on and (code[0] not in "67" or d.year == on.year):
                totals[code] += float(line["transactionAmount"])
        return [{"Code": c, "Description": ACCOUNTS.get(c, c), "Amount": f"{v:.2f}"} for c, v in sorted(totals.items()) if abs(v) >= 0.005]


@lru_cache(maxsize=4)
def _books(today: date) -> _Books:
    return _Books(today)


class DemoClient:
    """Read-only stand-in for YukiClient over the fictional books."""

    can_write = False

    def __init__(self, today: date | None = None) -> None:
        self.today = today or date.today()

    @property
    def books(self) -> _Books:
        return _books(self.today)

    def administrations(self) -> list[dict[str, str]]:
        return [{"ID": ADMIN_ID, "Name": COMPANY, "StartDate": _iso(START)}]

    def gl_account_scheme(self, admin_id: str) -> list[dict[str, str]]:
        return [{"code": c, "descripton": n} for c, n in ACCOUNTS.items()]

    def gl_account_balance(self, admin_id: str, on: date) -> list[dict[str, str]]:
        return self.books.balance(on)

    def transaction_details(self, admin_id: str, start: date, end: date, code: str = "") -> list[dict[str, str]]:
        return [
            line for line in self.books.lines
            if start.isoformat() <= line["transactionDate"][:10] <= end.isoformat() and (not code or line["glAccountCode"] == code)
        ]

    def outstanding(self, admin_id: str, kind: str) -> list[dict[str, str]]:
        want = "Verkoopfactuur" if kind == "debtors" else "Inkoopfactuur"
        types = {d["ID"]: d["TypeDescription"] for d in self.books.docs}
        return [o for doc_id, o in self.books.open.items() if types.get(doc_id) == want]

    def documents_in_folder(self, folder: int, start: date, end: date) -> list[dict[str, str]]:
        return [
            {k: v for k, v in d.items() if k != "folder"}
            for d in self.books.docs
            if d["folder"] == folder and start.isoformat() <= d["DocumentDate"][:10] <= end.isoformat()
        ]

    def payment_methods(self) -> list[dict[str, str]]:
        return [{"ID": str(PRIVATE_PAYMENT), "Description": "Privé betaald (onkosten nota)"}, {"ID": "4", "Description": "Bancontact"}]

    def upload_document(self, *args, **kwargs) -> str:
        raise YukiError("this is the demo company: connect your own Yuki to upload")
