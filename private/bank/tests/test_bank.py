import importlib
import time
from datetime import date, datetime

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app import categories, reports, store, sync
from app.categories import TRANSFER, categorize
from app.enablebanking import token


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("BANK_DB", str(tmp_path / "bank.db"))
    yield


# -- categories ---------------------------------------------------------------------
def test_categories_from_name_and_message():
    assert categorize(-54.2, "", "BETALING MET DEBETKAART 12/03 COLRUYT GENT") == "Groceries"
    assert categorize(-12, "Deliveroo", "") == "Eating out"
    assert categorize(-30, "Uber Eats", "") == "Eating out"  # before Transport's "uber"
    assert categorize(-15, "Uber BV", "") == "Transport"
    assert categorize(3400, "Studio NV", "Loon 03/2026") == "Salary"
    assert categorize(-1150, "Immo X", "Huur april") == "Rent"
    assert categorize(-100, "", "Geldopname aan automaat") == "Cash"
    assert categorize(-9, "Unknown shop", "") == categories.OTHER_OUT
    assert categorize(9, "Someone", "") == categories.OTHER_IN


def test_short_words_only_as_whole_words():
    assert categorize(-500, "", "Sparen voor later") == categories.OTHER_OUT  # not "spar"
    assert categorize(-20, "Spar Gent", "") == "Groceries"
    assert categorize(-50, "", "parentheses rentree") == categories.OTHER_OUT  # not "rent"


def test_own_transfers_and_my_rules_win():
    own = {"BE71096123456769"}
    assert categorize(-500, "", "Sparen", "BE71 0961 2345 6769", own) == TRANSFER
    assert categorize(-20, "Colruyt Gent", "", mine={"colruyt gent": "Eating out"}) == "Eating out"
    assert categorize(-20, "", "", "BE12000000000001", mine={"BE12000000000001": "Housing"}) == "Housing"


# -- reading from the bank ----------------------------------------------------------------
def test_normalize_signs_sides_and_ids():
    raw = [
        {"transaction_amount": {"amount": "12.50", "currency": "EUR"}, "credit_debit_indicator": "DBIT",
         "status": "BOOK", "booking_date": "2026-03-02", "creditor": {"name": "Colruyt"},
         "debtor": {"name": "Me"}, "entry_reference": "abc", "remittance_information": ["Card", "payment"]},
        {"transaction_amount": {"amount": "3400", "currency": "EUR"}, "credit_debit_indicator": "CRDT",
         "status": "BOOK", "booking_date": "2026-03-25", "debtor": {"name": "Studio NV"},
         "debtor_account": {"iban": "BE12 0000 0000 0004"}},
        # two identical coffees without an id
        {"transaction_amount": {"amount": "3.2"}, "credit_debit_indicator": "DBIT", "status": "BOOK",
         "booking_date": "2026-03-03", "creditor": {"name": "Cafe"}},
        {"transaction_amount": {"amount": "3.2"}, "credit_debit_indicator": "DBIT", "status": "BOOK",
         "booking_date": "2026-03-03", "creditor": {"name": "Cafe"}},
        {"transaction_amount": {"amount": "9"}, "credit_debit_indicator": "DBIT", "status": "PDNG",
         "value_date": "2026-03-04", "creditor": {"name": "Shop"}, "entry_reference": "x"},
    ]
    out = sync.normalize("acc", raw)
    assert [t["amount"] for t in out] == [-12.5, 3400, -3.2, -3.2, -9]
    assert out[0]["id"] == "acc:abc" and out[0]["counterparty"] == "Colruyt" and out[0]["text"] == "Card payment"
    assert out[1]["counterparty"] == "Studio NV" and out[1]["counterparty_iban"] == "BE12000000000004"
    assert out[2]["id"] != out[3]["id"]
    assert sync.normalize("acc", raw)[3]["id"] == out[3]["id"]  # the same id on the next read
    assert out[4]["status"] == "PDNG" and out[4]["day"] == "2026-03-04"


def test_pick_balance_prefers_booked():
    found = sync.pick_balance([
        {"balance_amount": {"amount": "10"}, "balance_type": "CLAV", "reference_date": "2026-03-01"},
        {"balance_amount": {"amount": "12"}, "balance_type": "CLBD", "reference_date": "2026-03-01"},
    ])
    assert found == (12.0, "CLBD", "2026-03-01")


def test_pending_ones_are_replaced_booked_ones_kept():
    store.save_link("s", "KBC", "BE", "2030-01-01T00:00:00+00:00", [{"uid": "a", "iban": "BE1"}])
    book = {"id": "a:1", "day": "2026-01-01", "amount": -5, "status": "BOOK"}
    assert store.save_transactions("a", [book, {"id": "a:p1", "day": "2026-01-02", "amount": -1, "status": "PDNG"}]) == 1
    assert store.save_transactions("a", [book, {"id": "a:p2", "day": "2026-01-03", "amount": -2, "status": "PDNG"}]) == 0
    ids = {t["id"] for t in store.transactions()}
    assert ids == {"a:1", "a:p2"}


def test_a_new_login_keeps_the_history_of_the_same_account():
    store.save_link("s1", "KBC", "BE", "2030-01-01", [{"uid": "old", "iban": "BE1"}])
    store.save_transactions("old", [{"id": "old:1", "day": "2026-01-01", "amount": -5, "status": "BOOK"}])
    store.save_balance("old", 100, "CLBD", "2026-01-01")
    store.save_link("s2", "KBC", "BE", "2030-06-01", [{"uid": "new", "iban": "BE1"}])
    assert [a["uid"] for a in store.accounts()] == ["new"]
    assert [(t["uid"], t["id"]) for t in store.transactions()] == [("new", "new:1")]
    assert [link["session_id"] for link in store.links()] == ["s2"]


def test_login_state_is_used_once():
    store.save_state("st", "KBC", "BE")
    assert store.take_state("st")["aspsp"] == "KBC"
    assert store.take_state("st") is None


# -- the schedule ---------------------------------------------------------------------
def test_schedule_due_after_a_slot_and_capped(monkeypatch):
    now = datetime(2026, 3, 10, 12, 0, tzinfo=sync.TZ)
    assert not sync.due(now)  # no bank login yet: nothing to read
    store.save_link("s", "KBC", "BE", "2030-01-01T00:00:00+00:00", [{"uid": "a", "iban": "BE1"}])
    assert sync.due(now)  # 06:30 and 11:30 have passed, nothing read yet
    monkeypatch.setattr(time, "time", lambda: now.timestamp())
    store.log_fetch("a", attended=False, ok=True)
    assert not sync.due(now)
    assert not sync.due(datetime(2026, 3, 10, 6, 0, tzinfo=sync.TZ))  # before the first slot
    later = datetime(2026, 3, 10, 22, 0, tzinfo=sync.TZ)
    assert sync.due(later)
    for _ in range(3):
        store.log_fetch("a", attended=False, ok=True)
    assert not sync.due(later)  # four unattended reads today already
    assert sync.next_slot(later) == datetime(2026, 3, 11, 6, 30, tzinfo=sync.TZ)


# -- reports ---------------------------------------------------------------------------
def _txs():
    own = {"BESAV"}
    rows = [
        {"id": "1", "uid": "cur", "day": "2026-01-25", "amount": 3000, "status": "BOOK", "counterparty": "Studio NV",
         "counterparty_iban": "", "text": "Loon"},
        {"id": "2", "uid": "cur", "day": "2026-01-03", "amount": -50, "status": "BOOK", "counterparty": "Colruyt",
         "counterparty_iban": "", "text": ""},
        {"id": "3", "uid": "cur", "day": "2026-02-03", "amount": -70, "status": "BOOK", "counterparty": "Colruyt",
         "counterparty_iban": "", "text": ""},
        {"id": "4", "uid": "cur", "day": "2026-02-02", "amount": -500, "status": "BOOK", "counterparty": "",
         "counterparty_iban": "BESAV", "text": "Sparen"},
        {"id": "5", "uid": "sav", "day": "2026-02-02", "amount": 500, "status": "BOOK", "counterparty": "",
         "counterparty_iban": "BECUR", "text": "Sparen"},
        {"id": "6", "uid": "cur", "day": "2026-02-10", "amount": -20, "status": "PDNG", "counterparty": "Lidl",
         "counterparty_iban": "", "text": ""},
    ]
    return reports.label(rows, own | {"BECUR"}, {})


def test_summary_totals_and_breakdowns():
    s = reports.summarize(_txs(), date(2026, 1, 1), date(2026, 2, 28))
    assert (s["income"], s["spending"], s["net"]) == (3000, 120, 2880)
    assert s["transfers"] == 500 and s["pending"] == 1
    assert [m["month"] for m in s["months"]] == ["2026-01", "2026-02"]
    assert s["months"][0] == {"month": "2026-01", "income": 3000, "spending": 50, "net": 2950}
    groceries = s["spending_categories"][0]
    assert groceries["name"] == "Groceries" and groceries["total"] == 120 and groceries["count"] == 2
    assert groceries["months"] == {"2026-01": 50, "2026-02": 70}
    assert groceries["who"][0]["name"] == "Colruyt"
    assert s["income_categories"][0]["name"] == "Salary"


def test_balance_history_walks_back_from_today():
    accounts = [{"uid": "cur", "balance": 1000, "balance_date": "2026-02-05"}]
    txs = [{"uid": "cur", "day": "2026-02-03", "amount": -70, "status": "BOOK"},
           {"uid": "cur", "day": "2026-02-01", "amount": 200, "status": "BOOK"}]
    h = {p["day"]: p["balance"] for p in reports.balance_history(accounts, txs, date(2026, 1, 31), date(2026, 2, 5))}
    assert h["2026-02-05"] == 1000
    assert h["2026-02-03"] == 1000 and h["2026-02-02"] == 1070
    assert h["2026-02-01"] == 1070 and h["2026-01-31"] == 870


# -- Enable Banking's token ---------------------------------------------------------------
def test_token_is_signed_for_enable_banking():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    t = token("app-123", pem, now=1_700_000_000)
    assert jwt.get_unverified_header(t)["kid"] == "app-123"
    body = jwt.decode(t, key.public_key(), algorithms=["RS256"], audience="api.enablebanking.com",
                      options={"verify_exp": False})
    assert body["iss"] == "enablebanking.com" and body["exp"] - body["iat"] == 3600


# -- the API --------------------------------------------------------------------------
def _client(monkeypatch, gate="", demo=False):
    monkeypatch.setenv("PRIVATE_GATE_SECRET", gate)
    monkeypatch.setenv("BANK_DEMO", "1" if demo else "")
    from fastapi.testclient import TestClient

    import app.main as main
    importlib.reload(main)
    return TestClient(main.app)


def test_gate_and_origin(monkeypatch):
    with _client(monkeypatch, gate="s3cret") as c:
        assert c.get("/api/status").status_code == 403
        assert c.get("/api/status", headers={"x-private-gate": "s3cret"}).status_code == 200
        assert c.put("/api/rules", json={"who": "x", "category": "Housing"},
                     headers={"x-private-gate": "s3cret"}).status_code == 403
        assert c.put("/api/rules", json={"who": "x", "category": "Housing"},
                     headers={"x-private-gate": "s3cret", "origin": "https://private.learnfromdata.ai"}).status_code == 200
        assert c.get("/health").text == "ok"


def test_demo_overview(monkeypatch):
    with _client(monkeypatch, demo=True) as c:
        st = c.get("/api/status").json()
        assert st["demo"] and len(st["accounts"]) == 2
        today = date.today()
        ov = c.get("/api/overview", params={"start": f"{today.year}-01-01", "end": today.isoformat()}).json()
        assert ov["income"] > 0 and ov["spending"] > 0
        assert ov["balances"][-1]["balance"] == ov["balance"] == 20650
        names = {cat["name"] for cat in ov["spending_categories"]}
        assert {"Life", "Recurring"} <= names and not {"Groceries", "Eating out"} & names
        assert TRANSFER not in names
        txs = c.get("/api/transactions", params={"start": f"{today.year}-01-01"}).json()["transactions"]
        assert any(t["pending"] for t in txs)


def test_network_failure_is_logged_so_the_schedule_waits(monkeypatch):
    store.save_link("s", "KBC", "BE", "2030-01-01T00:00:00+00:00", [{"uid": "a", "iban": "BE1"}])

    class Down:
        def balances(self, *a, **k):
            raise ConnectionError("down")

    res = sync.sync_all(eb=Down())
    assert res["errors"] == ["The bank could not be reached."]
    assert store.last_fetch(ok=False) is not None
    assert not sync.due(datetime.now(sync.TZ))  # logged: no retry until the next slot


def test_card_payments_and_own_names():
    from app.categories import merchant, own_markers
    assert merchant("AH 3024 BE9000 GENT Betaling met Apple Pay via Debit Mastercard 04-12-2026 om 16.33 uur") == "AH 3024"
    assert merchant("CCV*DE PAPEGAAI BE9000 GENT Betaling met KBC-Debetkaart") == "DE PAPEGAAI"
    assert merchant("Dott bike bill 1 2 NL1013CR Amsterdam Betaling met Apple Pay") == "Dott bike bill 1 2"
    assert merchant("globaltips LTLT-03231 Vilnius Betaling met Apple Pay") == "globaltips"
    assert merchant("PIRCIUPIU KARCEMA LTUNKNOWN VARENOS R. Betaling met Apple Pay") == "PIRCIUPIU KARCEMA"
    assert merchant("Geldopneming via Debit Mastercard OSH-BRANCH 1 OSH KG") == "Cash withdrawal"
    assert merchant("Huur april") == ""
    own = own_markers([{"iban": "BE12 3456 7890 1234", "name": "PEETERS JOSé"}])
    assert categorize(-44, "J. PEETERS", "Refund uber", "NL00BUNQ0000000000", own) == "Bunq"
    assert categorize(-44, "J. PEETERS", "Refund", "NL00ABNA0000000000", own) == TRANSFER
    assert categorize(20, "A. Janssens  Jose Peeters CJ", "NL00 BUNQ 0000 BIC: BUNQNL2A", "", own) == "Bunq"
    assert categorize(-305, "PEETERS JOSé", "Woningkrediet Terugbetaling", "BE00", own) == "Mortgage"
    assert categorize(-5000, "BOLERO 1234567", "") == "Stocks"
    assert categorize(500, "BOLERO", "Opname") == "Stocks"
    assert categorize(-50, "BOLERO", "Huur") == "Stocks"  # the broker wins
    assert categorize(-955, "", "KBC-Kredietkaart Afrekening 100") == "Credit card"
    assert categorize(-20, "A. Janssens  Jose Peeters CJ", "", "NL28", own) == categories.OTHER_OUT
    assert categorize(-1, "", "BE1234567890 1234", "BE12 3456 7890 1234".replace(" ", ""), own) == TRANSFER
    assert categorize(-14, "Tesla?BE?Supercharger", "") == "Transport"
    assert categorize(-216, "Cash withdrawal", "Geldopneming via Debit Mastercard") == "Cash"
    assert categorize(-46, "AH 3024", "") == "Groceries"


def test_label_uses_the_shop_of_a_card_payment():
    t = {"amount": -46.0, "counterparty": "", "counterparty_iban": "",
         "text": "AH 3024 BE9000 GENT Betaling met Apple Pay via Debit Mastercard"}
    (out,) = reports.label([t], set(), {"ah 3024": "Eating out"})
    assert out["who"] == "ah 3024" and out["category"] == "Eating out" and reports.display_name(out) == "AH 3024"


def test_pay_from_your_company_is_income():
    own = categories.own_markers([{"iban": "BE11 1111 1111 1111", "name": "PEETERS JOSé"},
                                  {"iban": "BE22 2222 2222 2222", "name": "STUDIO PEETERS COMMV"}])
    company, me = "BE22222222222222", "BE11111111111111"
    assert categorize(3000, "STUDIO PEETERS COMMV", "STUDIO PEETERS COMMV Overschrijving LOON", company, own) == "Salary"
    assert categorize(-3000, "PEETERS JOSé", "PEETERS JOSé Overschrijving LOON", me, own) == "Salary"
    assert categorize(400, "STUDIO PEETERS COMMV", "Overschrijving HUUR", company, own) == "Rent"
    assert categorize(5000, "STUDIO PEETERS COMMV", "Dividend 2025", company, own) == "Dividends"
    assert categorize(40, "STUDIO PEETERS COMMV", "Onkosten maart", company, own) == TRANSFER
    assert categorize(-100, "", "", "", own, {"parkhof": "Syndicus"}) == categories.OTHER_OUT  # no name: no rule
    assert categorize(-100, "Parkhof", "123", "", own, {"parkhof": "Syndicus"}) == "Syndicus"
    assert categorize(50, "VME PARKHOF", "Overschrijving", "BE00", own) == "Syndicus"
    assert "Salary" in categories.all_categories()["spending"]


def test_a_company_account_starts_out_of_all_accounts():
    assert store.is_business({"product": "KBC Business PRO Account Package", "name": "X"})
    assert store.is_business({"product": "Zichtrekening", "name": "STUDIO PEETERS COMMV"})
    assert not store.is_business({"product": "KBC Plus Account", "name": "PEETERS JOSé"})
    store.save_link("s", "KBC", "BE", "2030-01-01", [{"uid": "me", "iban": "BE1", "name": "PEETERS JOSé"},
                                                    {"uid": "co", "iban": "BE2", "name": "STUDIO PEETERS BV"}])
    assert {a["uid"]: a["hidden"] for a in store.accounts()} == {"me": 0, "co": 1}


def test_money_to_an_account_out_of_view_counts():
    me = {"iban": "BE11 1111 1111 1111", "name": "PEETERS JOSé"}
    co = {"iban": "BE22 2222 2222 2222", "name": "STUDIO PEETERS COMMV"}
    both = categories.own_markers([me, co], [me, co])
    mine = categories.own_markers([me, co], [me])
    assert categorize(-500, "STUDIO PEETERS COMMV", "", "BE22222222222222", both) == TRANSFER
    assert categorize(-500, "STUDIO PEETERS COMMV", "", "BE22222222222222", mine) == "Rekening courant"
    assert categorize(80, "STUDIO PEETERS COMMV", "Onkosten", "BE22222222222222", mine) == "Rekening courant"
    other = categories.own_markers([me, co, {"iban": "BE33 3333 3333 3333", "name": "PEETERS JOSé"}], [me])
    assert categorize(-50, "PEETERS JOSé", "", "BE33333333333333", other) == categories.OTHER_OWN
    assert categorize(3000, "STUDIO PEETERS COMMV", "LOON", "BE22222222222222", mine) == "Salary"


def test_day_to_day_leaves_out_the_big_one_offs():
    rows = [{"uid": "a", "day": "2026-03-02", "amount": a, "status": "BOOK", "category": c, "who": c.lower(),
             "counterparty": c, "counterparty_iban": "", "text": ""}
            for a, c in [(3000, "Salary"), (10000, "Dividends"), (-5000, "Stocks"), (-400, "Rekening courant"),
                         (-60, "Groceries")]]
    s = reports.summarize(rows, date(2026, 3, 1), date(2026, 3, 31), categories.BIG_EVENTS)
    assert (s["income"], s["spending"]) == (3000, 60)
    assert s["left_out"] == {"in": 10000, "out": 5400, "categories": ["Dividends", "Rekening courant", "Stocks"]}
    assert reports.summarize(rows, date(2026, 3, 1), date(2026, 3, 31))["income"] == 13000


def test_plan_a_year_in_twelfths_and_a_month_apart(monkeypatch):
    monkeypatch.setitem(categories.PLAN, "out", ["Groceries"])
    store.set_plan(2026, "out", "Groceries", 0, 1200)
    store.set_plan(2026, "out", "Groceries", 8, 0)  # nothing in August
    store.set_plan(2026, "in", "Salary", 0, 36000)
    store.set_plan(2027, "in", "Salary", 0, 48000)
    start, end = date(2026, 7, 1), date(2027, 1, 31)
    s = reports.summarize(reports.planned(store.plans(), start, end), start, end)
    assert [m["spending"] for m in s["months"]] == [100, 0, 100, 100, 100, 100, 0]
    assert [m["income"] for m in s["months"]] == [3000] * 6 + [4000]
    assert [c["name"] for c in s["spending_categories"]] == ["Groceries"]
    monkeypatch.setitem(categories.PLAN, "out", ["Mortgage"])  # stored, but no longer planned: out of sight
    assert reports.planned(store.plans(), start, end)[0]["category"] == "Salary"
    assert all(t["category"] == "Salary" for t in reports.planned(store.plans(), start, end))
    store.set_plan(2026, "out", "Groceries", 8, None)
    assert [(p["kind"], p["month"]) for p in store.plans(2026)] == [("in", 0)]
    assert store.plan_years() == [2026, 2027]


def test_plan_over_the_api(monkeypatch):
    with _client(monkeypatch) as c:
        ok = c.put("/api/plan", json={"year": 2026, "kind": "out", "category": "Mortgage", "month": 0, "amount": 1200})
        assert ok.status_code == 200
        assert c.put("/api/plan", json={"year": 2026, "kind": "out", "category": "Groceries", "month": 0,
                                        "amount": 1}).status_code == 400
        assert c.put("/api/plan", json={"year": 2026, "kind": "x", "category": "G", "month": 0, "amount": 1}).status_code == 400
        assert c.put("/api/plan", json={"year": 2026, "kind": "in", "category": "G", "month": 13, "amount": 1}).status_code == 400
        assert c.get("/api/plan", params={"year": 2026}).json()["rows"][0]["amount"] == 1200
        ov = c.get("/api/overview", params={"start": "2026-01-01", "end": "2026-12-31", "mode": "plan"}).json()
        assert ov["spending"] == 1200 and len(ov["months"]) == 12


def test_plan_from_what_happened_puts_the_rest_in_life():
    rows = [{"uid": "a", "day": "2026-03-02", "amount": a, "status": "BOOK", "category": c, "who": c.lower(),
             "counterparty": c, "counterparty_iban": "", "text": ""}
            for a, c in [(3000, "Salary"), (10000, "Dividends"), (-1000, "Mortgage"), (-5000, "Stocks"),
                         (-400, "Rekening courant"), (-62, "Groceries"), (-40, "Eating out"), (-8, "Other spending"),
                         (-90, "Utilities"), (-30, "Insurance")]]
    s = reports.summarize(rows, date(2026, 3, 1), date(2026, 3, 31))
    assert reports.plan_from(s) == {("in", "Salary"): 3000, ("in", "Dividends"): 10000, ("out", "Mortgage"): 1000,
                                    ("out", "Recurring"): 120, ("out", "Life"): 110}


def test_spending_is_shown_on_the_plan_lines():
    g = categories.group
    assert g(-50, "Utilities") == g(-9, "Subscriptions") == g(-30, "Insurance") == "Recurring"
    assert g(-1000, "Mortgage") == "Mortgage" and g(-200, "Bunq") == "Bunq"
    assert g(-60, "Groceries") == g(-40, "Eating out") == g(-900, "Taxes") == g(-5, "Other spending") == "Life"
    assert g(-5000, "Stocks") == "Stocks" and g(-400, "Rekening courant") == "Rekening courant"
    assert g(-100, TRANSFER) == TRANSFER
    assert g(30, "Refunds") == "Refunds" and g(3000, "Salary") == "Salary"
