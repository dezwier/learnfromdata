from datetime import date

from app import reports


def line(code, amount, day="2026-11-30", desc="x", name="", entry=None):
    return {"account": code, "amount": amount, "date": day, "description": desc, "contact": name, "document": "", "entry": entry}


NAMES = {"499900": "Rekening onbekend", "440000": "Leveranciers", "610100": "Huur"}


def test_bank_lines_are_classified_by_counter_booking():
    lines = [
        line("550000", -50, desc="pay supplier"), line("440000", 50, desc="pay supplier", name="Telenet"),
        line("550000", 306.06, desc="vat refund"), line("499900", -306.06, desc="vat refund"),
        line("550000", -305, desc="rent", day="2026-11-01"),
        line("610100", 305, desc="rent", day="2026-11-01"),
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
    return {"code": code, "name": name, "amount": amount}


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
    def doc(i, kind, amount, day):
        return {"id": i, "kind": kind, "date": day, "contact": "", "subject": "", "reference": "", "amount": amount}

    docs = [doc("paid", "purchase", 10, "2026-01-01"), doc("late", "purchase", 20, "2026-02-01"),
            doc("part", "sales", 30, "2026-03-01"), doc("new", "sales", 40, "2026-04-01")]
    open_items = [
        {"document": "late", "open": 20, "due": "2026-02-15", "contact": "Telenet", "description": "", "reference": ""},
        {"document": "part", "open": 5, "due": "2026-12-31", "contact": "", "description": "", "reference": ""},
    ]
    rows = {r["id"]: r for r in reports.invoices(docs, open_items, {"paid", "late", "part"}, date(2026, 6, 1))}
    assert rows["paid"]["status"] == "paid" and rows["paid"]["open"] == 0
    assert rows["late"]["status"] == "overdue" and rows["late"]["contact"] == "Telenet"
    assert rows["part"]["status"] == "partial" and rows["part"]["kind"] == "sales"
    assert rows["new"]["status"] == "pending" and rows["new"]["open"] == 40


def test_short_description_strips_prefix_and_amount_echo():
    raw = ("Binnenlandse overschrijvingen - SEPA credit transfers : Overschrijving te uwen gunste "
           "| Netto bedrag: 306,060 : BTW - TERUGBETALING | Klantreferentie: 1   ")
    assert reports.short_description(raw) == "Overschrijving te uwen gunste · BTW - TERUGBETALING"
    card = ("Kaarten : Betaling met debetkaart binnen eurozone | Netto bedrag: 13,440 : | Debet ATM/POS - Gemaskeerde PAN "
            "of kaartnummer: 5559200000003066 - Kaartschema: TINA - Terminalnummer: 000000 - Volgnummer verrichting: "
            "277602 - Datum verrichting: 02-12-26 - Uur")
    assert reports.short_description(card) == "Betaling met debetkaart · TINA 02-12-26"
    sepa = ("Binnenlandse overschrijvingen - SEPA credit transfers : Enkelvoudige overschrijving | Netto bedrag: 409,300 : "
            "| Overschrijving of storting met een gestructureerde mededeling: 926395335372 | XERIUS SOCIAAL VERZEKERINGSFONDS")
    assert reports.short_description(sepa) == "Enkelvoudige overschrijving · Mededeling 926395335372 · XERIUS SOCIAAL VERZEKERINGSFONDS"
    assert reports.short_description("Balan&#39;z") == "Balan'z"


def test_rekening_courant_reconciles_and_flags_unmatched_transfers_from_director():
    accounts = [{"code": "484000", "name": "RC Desiré De Waele", "amount": -600.0}]
    lines = [
        line("484000", -500, day="2026-07-29", desc="Overschrijving | DE WAELE DESIR?"),
        line("484000", 100, day="2026-08-01", desc="Terugbetaling"),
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
    lines_second = [line("700000", -500), line("550000", 500)]
    assert reports.first_year_is_extended(first, second, lines_second)
    # A normal second year: its balance equals its own bookings.
    assert not reports.first_year_is_extended(first, [bal("700000", "Omzet", -500)], lines_second)


def test_bank_lines_pair_on_booking_id_when_the_platform_has_one():
    # Exact Online: the bank line and its counter-entry share an entry, not the description.
    lines = [line("550000", -50, desc="SEPA 123", entry="20-7"), line("440000", 50, desc="Telenet invoice", entry="20-7")]
    assert reports.bank_lines(lines, NAMES)[0]["status"] == "invoice"


def test_link_invoices_by_contact_and_amount():
    from app import reports as r

    bank = [
        {"date": "2026-03-10", "amount": -121.0, "contact": "Telco One", "status": "invoice"},
        {"date": "2026-04-10", "amount": -121.0, "contact": "Telco One", "status": "invoice"},
        {"date": "2026-05-02", "amount": -50.0, "contact": "XERIUS ONDERLINGE KAS", "status": "invoice"},
        {"date": "2026-05-03", "amount": -9.0, "contact": "Nobody", "status": "invoice"},
        {"date": "2026-05-04", "amount": -121.0, "contact": "Telco One", "status": "booked"},
    ]
    inv = [
        {"id": "a", "file": "fa", "kind": "purchase", "contact": "Telco One", "reference": "T1", "date": "2026-03-01", "amount": 121.0},
        {"id": "b", "file": "fb", "kind": "purchase", "contact": "Telco One", "reference": "T2", "date": "2026-04-01", "amount": 121.0},
        {"id": "c", "file": "fc", "kind": "purchase", "contact": "Xerius Sociaal Fonds", "reference": "X", "date": "2026-04-20", "amount": 50.0},
        {"id": "d", "file": "", "kind": "purchase", "contact": "Nobody", "reference": "", "date": "2026-05-01", "amount": 9.0},
    ]
    r.link_invoices(bank, inv)
    assert [b.get("invoice", {}).get("file") for b in bank] == ["fa", "fb", "fc", None, None]


def test_check_items_carry_their_invoices():
    from datetime import date

    from app import checks

    rows = [
        {"id": "1", "file": "f1", "kind": "purchase", "contact": "Druk & Zo", "reference": "DZ 1", "date": "2026-10-01",
         "amount": 214.75, "open": 214.75, "status": "open", "description": ""},
        {"id": "2", "file": "f2", "kind": "purchase", "contact": "Druk & Zo", "reference": "DZ1", "date": "2026-10-01",
         "amount": 214.75, "open": 214.75, "status": "pending", "description": ""},
    ]
    dup = checks.duplicate_invoices(rows)[0]
    assert [d["file"] for d in dup["items"][0]["docs"]] == ["f1", "f2"]
    assert dup["items"][0]["compare"] is True  # copies of one invoice: side by side
    pending = checks.pending_documents(rows, date(2026, 12, 7))[0]
    assert pending["items"][0]["docs"][0]["file"] == "f2"
    assert "compare" not in pending["items"][0]
