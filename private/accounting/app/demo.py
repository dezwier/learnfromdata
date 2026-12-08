"""A fictional company behind the neutral interface (ledger.py), like any real platform.

Shown to visitors who are not signed in, or have not connected their books yet. Every page
and check runs on it exactly as on real books. All names and amounts are made up.
"""

from __future__ import annotations

import io
import random
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache

from .ledger import LedgerError

ADMIN_ID = "demo"
COMPANY = "Atelier Noord BV (demo)"
START = date(2021, 1, 1)

ACCOUNTS = {
    "400000": "Klanten",
    "440000": "Leveranciers",
    "488000": "RC Jan Peeters",
    "471000": "Uit te keren dividenden",
    "494000": "Btw aftrekbaar",
    "494100": "Btw over leveringen/diensten belast aan 21%",
    "494500": "Spiegelrekening btw-aangiften",
    "494900": "Rekening courant Btw",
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
VAT_RATE = 0.21
NO_VAT = {"610000", "613000"}  # office rent and insurance: no VAT


def _split(total: float) -> tuple[float, float]:
    """An amount including 21% VAT: (net, VAT)."""
    net = round(total / (1 + VAT_RATE), 2)
    return net, round(total - net, 2)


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
    return d.isoformat()


class _Books:
    """Double-entry lines, documents and open items for every year since START."""

    def __init__(self, today: date) -> None:
        self.today = today
        self.lines: list[dict] = []
        self.docs: list[dict] = []
        self.open: dict[str, dict] = {}
        r = random.Random(2021)
        n = 0

        entry_no = 0

        def book(d: date, desc: str, entries: list[tuple[str, float]], contact: str = "", doc: str = "") -> None:
            nonlocal entry_no
            entry_no += 1
            for code, amount in entries:
                self.lines.append({
                    "account": code,
                    "date": _iso(d),
                    "description": desc,
                    "amount": round(amount, 2),
                    "contact": contact,
                    "document": doc,
                    "entry": f"e{entry_no}",
                })

        def document(kind: str, d: date, contact: str, amount: float, subject: str) -> str:
            nonlocal n
            n += 1
            doc_id = f"demo-{n:05d}"
            prefix = "VF" if kind == "sales" else "IF"
            self.docs.append({
                "id": doc_id,
                "kind": kind,
                "date": _iso(d),
                "contact": contact,
                "subject": subject,
                "reference": f"{prefix}{d.year}-{n:04d}",
                "amount": round(amount, 2),
                "file": doc_id,
            })
            return doc_id

        def unpaid(doc_id: str, d: date, due: date, contact: str, amount: float, subject: str, ref: str) -> None:
            self.open[doc_id] = {
                "document": doc_id, "due": _iso(due), "open": round(amount, 2),
                "contact": contact, "description": subject, "reference": ref,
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
                net, vat = _split(amount)
                book(d, f"Factuur {customer}", [("400000", amount), ("700000", -net), ("494100", -vat)], customer, doc)
                paid = d + timedelta(days=r.choice((21, 28, 35, 44)))
                if paid <= today:
                    book(paid, f"Overschrijving te uwen gunste · {customer}", [("550000", amount), ("400000", -amount)], customer)
                else:
                    unpaid(doc, d, d + timedelta(days=30), customer, amount, subject, self.docs[-1]["reference"])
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
                net, vat = (amount, 0.0) if code in NO_VAT else _split(amount)
                book(d, f"Factuur {supplier}", [(code, net), *([("494000", vat)] if vat else []), ("440000", -amount)],
                     supplier, doc)
                paid = d + timedelta(days=2 if "opdracht" in pay_desc or "Domic" in pay_desc else 20)
                # The current year misses one rent payment: shows up under Checks.
                skip = supplier == "Kantoren Zuid" and y == today.year and m == max(1, today.month - 2)
                if paid <= today and not skip:
                    book(paid, f"{pay_desc} · {month:%m/%Y}", [("440000", amount), ("550000", -amount)], supplier)
                else:
                    unpaid(doc, d, d + timedelta(days=30), supplier, amount, subject, self.docs[-1]["reference"])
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
            net, vat = _split(214.75)
            book(dup_date, "Factuur Druk & Zo", [("640000", net), ("494000", vat), ("440000", -214.75)], "Druk & Zo", doc)
            unpaid(doc, dup_date, dup_date + timedelta(days=30), "Druk & Zo", 214.75, "Visitekaartjes", "DZ 2026/118")
            self.docs[-1]["reference"] = "DZ 2026/118" if _ == 0 else "DZ2026118"
        document("purchase", today - timedelta(days=3), "Koffie Corner", 38.6, "Klantenlunch")  # not booked yet
        # Social contributions invoiced to the company, then reversed by a credit note (rebooked as
        # the director's benefit in kind) that nobody linked to the invoice: both still look open.
        for d, contact, amount, subject in ((today - timedelta(days=120), "Sociaal Fonds Midden vzw", 1265.4,
                                             "Sociale bijdragen kwartaal"),
                                            (today - timedelta(days=6), "Sociaal Fonds Ondernemingsloket", -1265.4,
                                             "Creditnota sociale bijdragen · voordeel van alle aard")):
            doc = document("purchase", d, contact, amount, subject)
            book(d, subject, [("640000", amount), ("440000", -amount)], contact, doc)
            unpaid(doc, d, d + timedelta(days=30), contact, amount, subject, self.docs[-1]["reference"])
        # Two bookings on an account that looks odd, for the AI review on Checks to find: a laptop as a
        # phone cost, and a toy paid privately as a company cost.
        laptop = today - timedelta(days=40)
        net, vat = _split(1899.0)
        book(laptop, "Bancontact · COOLBLUE · MacBook Pro 14", [("616000", net), ("494000", vat), ("550000", -1899.0)],
             "Coolblue")
        book(today - timedelta(days=33), "Onkostennota Jan Peeters · Bol.com LEGO Technic",
             [("640000", 149.99), ("488000", -149.99)], "Bol.com")

        # VAT: a return at the end of each quarter that is over, paid on the 20th of the next month
        # (a refund comes about two months later). The running quarter stays open.
        q_start = START
        while True:
            nxt = date(q_start.year + (q_start.month > 9), (q_start.month + 2) % 12 + 1, 1)
            q_end = nxt - timedelta(days=1)
            if q_end >= today:
                break
            lo, hi = q_start.isoformat(), q_end.isoformat()
            net = round(sum(line["amount"] for line in self.lines
                            if line["account"] in ("494000", "494100") and lo <= line["date"] <= hi), 2)
            period = f"{q_start:%B %Y} - {q_end:%B %Y}".lower()
            book(q_end, f"Btw-aangifte {period}", [("494900", net), ("494500", -net)])
            settle = (q_end + timedelta(days=20)) if net < 0 else (q_end + timedelta(days=60))
            if settle <= today:
                desc = "Overschrijving · FOD FINANCIEN BTW" if net < 0 else "Overschrijving te uwen gunste · BTW - TERUGBETALING"
                book(settle, desc, [("550000", net), ("494900", -net)], "FOD Financiën")
            q_start = q_end + timedelta(days=1)

    # -- balances, as every platform reports them ---------------------------------
    def balance(self, on: date) -> list[dict]:
        totals: dict[str, float] = defaultdict(float)
        for line in self.lines:
            d = date.fromisoformat(line["date"])
            code = line["account"]
            # Income and cost accounts count from the start of the year, the others since the start.
            if d <= on and (code[0] not in "67" or d.year == on.year):
                totals[code] += line["amount"]
        return [{"code": c, "name": ACCOUNTS.get(c, c), "amount": round(v, 2)} for c, v in sorted(totals.items()) if abs(v) >= 0.005]


@lru_cache(maxsize=4)
def _books(today: date) -> _Books:
    return _Books(today)


class DemoLedger:
    """The fictional books behind the neutral interface (ledger.py). Read-only."""

    platform = "demo"
    can_upload = False

    def __init__(self, today: date | None = None) -> None:
        self.today = today or date.today()

    @property
    def books(self) -> _Books:
        return _books(self.today)

    def companies(self) -> list[dict]:
        return [{"id": ADMIN_ID, "name": COMPANY, "start": START.isoformat()}]

    def account_names(self, company: str) -> dict[str, str]:
        return dict(ACCOUNTS)

    def balances(self, company: str, on: date) -> list[dict]:
        return self.books.balance(on)

    def lines(self, company: str, start: date, end: date) -> list[dict]:
        return [line for line in self.books.lines if start.isoformat() <= line["date"] <= end.isoformat()]

    def documents(self, company: str, kind: str, start: date, end: date) -> list[dict]:
        return [d for d in self.books.docs if d["kind"] == kind and start.isoformat() <= d["date"] <= end.isoformat()]

    def open_items(self, company: str, kind: str) -> list[dict]:
        kinds = {d["id"]: d["kind"] for d in self.books.docs}
        return [o for doc_id, o in self.books.open.items() if kinds.get(doc_id) == kind]

    def document_file(self, company: str, file: str) -> dict:
        doc = next((d for d in self.books.docs if d["id"] == file), None)
        if doc is None:
            raise LedgerError("unknown document")
        return {"name": f"{doc['reference']}.png", "data": _invoice_image(doc)}

    def payment_methods(self) -> list[dict]:
        return [{"id": 10, "name": "Privé betaald (onkosten nota)"}, {"id": 4, "name": "Bancontact"}]

    def upload(self, *args, **kwargs) -> str:
        raise LedgerError("this is the demo company: connect your own books to upload")


def _invoice_image(doc: dict) -> bytes:
    """A made-up invoice for a demo document, as a PNG."""
    from PIL import Image, ImageDraw, ImageFont

    sales = doc["kind"] == "sales"
    seller, buyer = (COMPANY, doc["contact"]) if sales else (doc["contact"], COMPANY)
    net = round(doc["amount"] / 1.21, 2)
    img = Image.new("RGB", (1240, 1754), "white")  # A4 at 150 dpi
    draw = ImageDraw.Draw(img)
    font = lambda size: ImageFont.load_default(size=size)  # noqa: E731
    euro = lambda v: f"EUR {v:,.2f}".replace(",", " ")  # noqa: E731
    draw.text((100, 100), seller, fill="black", font=font(44))
    draw.text((100, 170), "Demo invoice: not a real document", fill="#a33", font=font(26))
    draw.text((100, 300), "INVOICE", fill="black", font=font(64))
    rows = [("Number", doc["reference"]), ("Date", doc["date"]), ("To", buyer)]
    for i, (k, v) in enumerate(rows):
        draw.text((100, 420 + i * 50), k, fill="#666", font=font(30))
        draw.text((330, 420 + i * 50), v, fill="black", font=font(30))
    y = 680
    draw.line((100, y, 1140, y), fill="#999", width=2)
    draw.text((100, y + 30), doc["subject"] or "Services", fill="black", font=font(32))
    draw.text((900, y + 30), euro(net), fill="black", font=font(32))
    for i, (k, v) in enumerate([("VAT 21%", round(doc["amount"] - net, 2)), ("Total", doc["amount"])]):
        draw.text((620, y + 150 + i * 55), k, fill="black", font=font(32))
        draw.text((900, y + 150 + i * 55), euro(v), fill="black", font=font(32))
    out = io.BytesIO()
    img.save(out, "PNG", optimize=True)
    return out.getvalue()
