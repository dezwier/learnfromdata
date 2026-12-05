from datetime import date

from app import reports


def line(code, amount, day="2026-11-30T00:00:00", desc="x", name=""):
    return {"glAccountCode": code, "transactionAmount": str(amount), "transactionDate": day, "description": desc, "fullName": name}


NAMES = {"499900": "Rekening onbekend", "440000": "Leveranciers", "610100": "Huur"}


def test_bank_lines_are_classified_by_counter_booking():
    lines = [
        line("550000", -50, desc="pay supplier"), line("440000", 50, desc="pay supplier", name="Telenet"),
        line("550000", 306.06, desc="vat refund"), line("499900", -306.06, desc="vat refund"),
        line("550000", -305, desc="rent", day="2026-11-01T00:00:00"),
        line("610100", 305, desc="rent", day="2026-11-01T00:00:00"),
        line("550000", -1, desc="orphan"),
    ]
    out = reports.bank_lines(lines, NAMES)
    rows = {r["description"]: r for r in out}
    assert rows["pay supplier"]["status"] == "invoice"
    assert rows["pay supplier"]["contact"] == "Telenet"
    assert rows["vat refund"]["status"] == "unmatched"
    assert rows["vat refund"]["bookedTo"] == [{"code": "499900", "name": "Rekening onbekend"}]
    assert rows["rent"]["status"] == "booked"
    assert rows["orphan"]["status"] == "unknown"
    assert out[-1]["date"] == "2026-11-01"  # newest first


def bal(code, name, amount):
    return {"Code": code, "Description": name, "Amount": str(amount)}


def test_income_and_expenses_per_year_and_category():
    data = {
        2025: [
            bal("700000", "Omzet", -1000), bal("790000", "Overgedragen winst", -500),
            bal("615200", "Erelonen boekhouders", 200), bal("610301", "Huurlasten bedrijfswagens- Tesla", 100),
            bal("694000", "Dividenden", 9999), bal("550000", "Bank", 50),
        ],
        2026: [
            bal("700000", "Omzet", -400), bal("615200", "Erelonen boekhouders", 50), bal("750300", "Rente lening aan {0}", -10),
            bal("670200", "Voorafbetalingen vennootschapsbelasting", 100), bal("771000", "Regularisatie belastingen", -20),
        ],
    }
    r = reports.income_and_expenses(data)
    assert r["years"] == [2026, 2025]
    assert [a["code"] for a in r["income"]] == ["700000", "750300"]  # 79 excluded
    assert r["income"][1]["name"] == "Rente lening aan"
    groups = {g["category"]: g for g in r["incomeGroups"]}
    assert [g["category"] for g in r["incomeGroups"]] == ["Revenue", "Other income"]
    assert groups["Revenue"]["years"] == {2026: 400, 2025: 1000}
    assert groups["Other income"]["years"] == {2026: 10, 2025: 0}
    assert [a["code"] for a in groups["Other income"]["accounts"]] == ["750300"]
    ap = r["appropriation"]
    assert [d["code"] for d in ap["distributions"]] == ["694000"]
    # 2025: 500 brought forward + 700 result - 9999 dividend
    assert ap["broughtForward"] == {2025: 500, 2026: -8799}  # open year continues from 2025
    assert ap["carriedForward"] == {2025: -8799, 2026: -8519}  # after 80 tax
    cats = {c["category"]: c["years"] for c in r["expenses"]}
    assert cats == {"Accountant & advisors": {2026: 50, 2025: 200}, "Company car": {2026: 0, 2025: 100}}
    # Corporate tax (67) less regularisations (77) is neither an expense nor income.
    assert [a["code"] for a in r["tax"]["accounts"]] == ["670200", "771000"]
    assert r["totals"]["tax"] == {2026: 80, 2025: 0}
    assert r["totals"]["beforeTax"] == {2026: 360, 2025: 700}
    assert r["totals"]["result"] == {2026: 280, 2025: 700}


def test_key_balances_finds_bank_and_rekening_courant():
    kb = reports.key_balances([
        bal("550000", "BE23", 305.69), bal("484000", "RC Desiré De Waele", -6478.32),
        bal("494900", "Rekening courant Btw", 306.06), bal("440000", "Leveranciers", -7013.18),
    ])
    assert kb["bank"] == [{"code": "550000", "name": "BE23", "amount": 305.69}]
    assert kb["rekeningCourant"] == [{"code": "484000", "name": "RC Desiré De Waele", "amount": -6478.32}]


def test_invoice_statuses():
    docs = [
        {"ID": "paid", "TypeDescription": "Aankoopfactuur", "Amount": "10", "DocumentDate": "2026-01-01"},
        {"ID": "late", "TypeDescription": "Aankoopfactuur", "Amount": "20", "DocumentDate": "2026-02-01"},
        {"ID": "part", "TypeDescription": "Verkoopfactuur", "Amount": "30", "DocumentDate": "2026-03-01"},
        {"ID": "new", "TypeDescription": "Verkoopfactuur", "Amount": "40", "DocumentDate": "2026-04-01"},
    ]
    open_items = [
        {"DocumentID": "late", "OpenAmount": "20", "DueDate": "2026-02-15", "Contact": "Telenet"},
        {"DocumentID": "part", "OpenAmount": "5", "DueDate": "2026-12-31"},
    ]
    rows = {r["id"]: r for r in reports.invoices(docs, open_items, {"paid", "late", "part"}, date(2026, 6, 1))}
    assert rows["paid"]["status"] == "paid" and rows["paid"]["open"] == 0
    assert rows["late"]["status"] == "overdue" and rows["late"]["contact"] == "Telenet"
    assert rows["part"]["status"] == "partial" and rows["part"]["kind"] == "sales"
    assert rows["new"]["status"] == "pending" and rows["new"]["open"] == 40


def test_short_description_strips_prefix_and_amount_echo():
    raw = ("Binnenlandse overschrijvingen - SEPA credit transfers : Overschrijving te uwen gunste "
           "| Netto bedrag: 306,060 : BTW - TERUGBETALING | Klantreferentie: 1   ")
    assert reports.short_description(raw) == "Overschrijving te uwen gunste · BTW - TERUGBETALING · Klantreferentie: 1"
    assert reports.short_description("Balan&#39;z") == "Balan'z"


def test_rekening_courant_reconciles_and_flags_unmatched_transfers_from_director():
    accounts = [{"code": "484000", "name": "RC Desiré De Waele", "amount": -600.0}]
    lines = [
        line("484000", -500, day="2026-07-29T00:00:00", desc="Overschrijving | DE WAELE DESIR?"),
        line("484000", 100, day="2026-08-01T00:00:00", desc="Terugbetaling"),
        line("550000", 9, desc="other"),
    ]
    bank = [
        {"status": "unmatched", "date": "2026-11-17", "amount": 267.53, "description": "x | DE WAELE DESIR?", "summary": "s"},
        {"status": "unmatched", "date": "2026-11-30", "amount": 306.06, "description": "SPF FIN", "summary": "t"},
        {"status": "booked", "date": "2026-10-01", "amount": 5, "description": "DE WAELE", "summary": "u"},
    ]
    rc = reports.rekening_courant(accounts, {"484000": -200.0}, lines, bank)
    assert rc["opening"] == 200 and rc["closing"] == 600
    assert rc["movements"] == 400 and rc["opening"] + rc["movements"] == rc["closing"]
    assert [(r["amount"], r["direction"]) for r in rc["lines"]] == [(500, "to_company"), (-100, "to_you")]
    assert rc["suggestions"] == [{"date": "2026-11-17", "amount": 267.53, "description": "s"}]


def test_extended_first_financial_year_is_detected():
    first = [bal("700000", "Omzet", -1000), bal("550000", "Bank", 999)]
    second = [bal("700000", "Omzet", -1500)]  # year-to-date since the start in the first year
    lines_second = [{"glAccountCode": "700000", "transactionAmount": "-500"}, {"glAccountCode": "550000", "transactionAmount": "500"}]
    assert reports.first_year_is_extended(first, second, lines_second)
    # A normal second year: its balance equals its own bookings.
    assert not reports.first_year_is_extended(first, [bal("700000", "Omzet", -500)], lines_second)
