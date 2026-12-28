"""AI help: opt-in, the five features with a fake LLM, the usage route, and Dutch chart mapping."""

import io
from datetime import date

import pytest
from app import ai, chartmap, connections, main, reports
from app.yuki import YukiClient
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from lfd_llm import Result, Usage
from PIL import Image

GATE = "gate"
ORIGIN = {"origin": "https://private.learnfromdata.ai"}


class FakeLLM:
    configured = True

    def __init__(self, json_value=None, text_value="Fine."):
        self.json_value = json_value or {}
        self.text_value = text_value
        self.calls = []

    def json(self, prompt, *, feature, images=(), **kw):
        self.calls.append({"feature": feature, "prompt": prompt, "images": list(images), **kw})
        return Result(self.json_value, Usage(feature=feature, model="gpt-5-mini", cost_usd=0.001))

    def text(self, messages, *, feature, **kw):
        self.calls.append({"feature": feature, "messages": messages, **kw})
        return Result(self.text_value, Usage(feature=feature, model="gpt-5-mini", cost_usd=0.001))


def client(monkeypatch, tmp_path, fake=None):
    monkeypatch.setattr(main, "GATE_SECRET", GATE)
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    monkeypatch.setenv("ACCOUNTING_SECRET", Fernet.generate_key().decode())
    monkeypatch.delenv("YUKI_ACCESS_KEY", raising=False)
    monkeypatch.setattr(ai, "llm", fake or FakeLLM())
    main.clear_cache(everyone=True)
    return TestClient(main.app)


def headers(email="", post=False):
    return {"x-private-gate": GATE, "x-user-email": email, **(ORIGIN if post else {})}


def png(w=40, h=60) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


def test_visitors_get_no_ai_and_signed_in_users_can_try_it_on_the_demo(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    assert c.get("/api/me", headers=headers()).json()["ai"] is False
    res = c.post("/api/demo/ai/ask", headers=headers(post=True), json={"question": "Why?"})
    assert res.status_code == 403 and "Log in" in res.json()["detail"]
    assert c.get("/api/me", headers=headers("ann@x.be")).json()["ai"] is True


def test_ai_is_off_until_a_connected_user_turns_it_on(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setattr(YukiClient, "administrations", lambda self: [{"ID": "a1", "Name": "Acme BV"}])
    c.post("/api/connection", headers=headers("ann@x.be", post=True), json={"accessKey": "k", "region": "be"})
    assert c.get("/api/me", headers=headers("ann@x.be")).json()["ai"] is False
    res = c.post("/api/ai/receipt", headers=headers("ann@x.be", post=True), files={"file": ("r.png", png(), "image/png")})
    assert res.status_code == 403 and "Books" in res.json()["detail"]
    assert c.put("/api/connection/ai", headers=headers("ann@x.be", post=True), json={"on": True}).status_code == 200
    assert c.get("/api/me", headers=headers("ann@x.be")).json()["ai"] is True
    # Connecting again keeps the choice; disconnecting forgets it.
    c.post("/api/connection", headers=headers("ann@x.be", post=True), json={"accessKey": "k2", "region": "be"})
    assert connections.get("ann@x.be").ai is True
    c.delete("/api/connection", headers=headers("ann@x.be", post=True))
    c.post("/api/connection", headers=headers("ann@x.be", post=True), json={"accessKey": "k2", "region": "be"})
    assert connections.get("ann@x.be").ai is False


def test_no_key_on_the_server_means_no_ai(monkeypatch, tmp_path):
    fake = FakeLLM()
    fake.configured = False
    c = client(monkeypatch, tmp_path, fake)
    me = c.get("/api/me", headers=headers("ann@x.be")).json()
    assert me["ai"] is False and me["aiConfigured"] is False
    assert c.post("/api/demo/ai/ask", headers=headers("ann@x.be", post=True), json={"question": "x"}).status_code == 503


@pytest.mark.parametrize("name,data", [("r.png", png()), ("r.pdf", None)])
def test_receipt_is_read_into_amount_and_note(monkeypatch, tmp_path, name, data):
    if data is None:  # a one-page PDF
        buf = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(buf, "PDF")
        data = buf.getvalue()
    fake = FakeLLM({"isInvoice": True, "supplier": "Bol.com", "date": "2026-03-04", "invoiceNumber": "F-123",
                    "total": "121,00", "vat": 21, "currency": "eur", "description": "Printer ink", "confidence": "high"})
    c = client(monkeypatch, tmp_path, fake)
    r = c.post("/api/ai/receipt", headers=headers("ann@x.be", post=True), files={"file": (name, data, "application/octet-stream")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["total"] == 121.0 and out["currency"] == "EUR" and out["date"] == "2026-03-04"
    assert out["remarks"] == "Bol.com · nr F-123 · 2026-03-04 · Printer ink"
    call = fake.calls[0]
    assert call["feature"] == "accounting_receipt" and len(call["images"]) == 1
    assert call["images"][0][:2] == b"\xff\xd8"  # sent as JPEG
    assert call["user_id"] == ai.user_ref("ann@x.be") and "ann@x.be" not in str(call)


def test_xml_e_invoice_is_sent_as_text(monkeypatch, tmp_path):
    fake = FakeLLM({"isInvoice": True, "total": 50})
    c = client(monkeypatch, tmp_path, fake)
    xml = b"<Invoice><cbc:PayableAmount>50.00</cbc:PayableAmount></Invoice>"
    assert c.post("/api/ai/receipt", headers=headers("ann@x.be", post=True), files={"file": ("e.xml", xml)}).status_code == 200
    assert "PayableAmount" in fake.calls[0]["prompt"] and fake.calls[0]["images"] == []


def test_bank_suggestions_keep_only_real_invoices_and_accounts(monkeypatch, tmp_path):
    fake = FakeLLM()
    c = client(monkeypatch, tmp_path, fake)
    lines = c.get("/api/demo/bank?year=2026", headers=headers("ann@x.be")).json()["lines"]
    unmatched = [line for line in lines if line["status"] == "unmatched"]
    assert unmatched, "the demo company has unmatched bank lines"
    first, second = unmatched[0]["id"], unmatched[-1]["id"]
    fake.json_value = {"suggestions": [
        {"id": first, "type": "invoice", "invoice": "I1", "why": "Same amount", "confidence": "high"},
        {"id": second, "type": "account", "account": "999999", "why": "Made up", "confidence": "high"},
        {"id": "nope", "type": "unknown"},
    ]}
    res = c.post("/api/demo/ai/bank?year=2026", headers=headers("ann@x.be", post=True)).json()
    by_id = {s["id"]: s for s in res["suggestions"]}
    assert set(by_id) == {first, second}
    assert by_id[first]["type"] == "invoice" and by_id[first]["invoice"]["contact"]
    assert by_id[second]["type"] == "unknown"  # an account that does not exist is dropped
    assert res["unmatched"] == len(unmatched)
    assert '"openInvoices"' in fake.calls[0]["prompt"]


def test_mail_is_written_from_the_checks(monkeypatch, tmp_path):
    fake = FakeLLM(text_value="Beste boekhouder, ...")
    c = client(monkeypatch, tmp_path, fake)
    points = [{"line": "In twice, could you remove one copy:", "items": ["Druk & Zo DZ 2026/118 (16/10/26, € 214,75)"]},
              {"line": "Nothing ticked", "items": []}, "junk"]
    res = c.post("/api/demo/ai/mail?year=2026", headers=headers("ann@x.be", post=True),
                 json={"language": "nl", "points": points})
    assert res.status_code == 200 and res.json()["text"] == "Beste boekhouder, ..."
    prompt = fake.calls[0]["messages"][-1]["content"]
    assert "Dutch" in prompt and "Points:" in prompt and fake.calls[0]["feature"] == "accounting_mail"
    assert "Druk & Zo DZ 2026/118" in prompt and "Nothing ticked" not in prompt
    res = c.post("/api/demo/ai/mail?year=2026", headers=headers("ann@x.be", post=True), json={"points": []})
    assert res.status_code == 400  # nothing ticked: nothing to write


def test_check_state_is_kept_per_user_and_visitors_keep_nothing(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    visitor = c.get("/api/demo/checks?year=2026", headers=headers()).json()
    assert visitor["saved"] is False and visitor["state"] == {}
    found = c.get("/api/demo/checks?year=2026", headers=headers("ann@x.be")).json()
    owners = [ch["owner"] for ch in found["checks"]]
    assert owners == sorted(owners, key=["you", "accountant", "info"].index)
    dup = next(ch for ch in found["checks"] if ch["id"] == "invoice-duplicates")
    k = dup["items"][0]["key"]
    put = lambda body, email="ann@x.be": c.put("/api/demo/checks/state", headers=headers(email, post=True), json=body)  # noqa: E731
    assert put({"keys": [k], "sent": True}).status_code == 200
    assert put({"keys": [k], "answer": "paid", "note": " by card "}).json()["state"][k]["sent"] == date.today().isoformat()
    assert put({"keys": ["not-a-key"], "sent": True}).status_code == 400
    assert put({"keys": [k], "sent": True}, email="").status_code == 401
    state = c.get("/api/demo/checks?year=2026", headers=headers("ann@x.be")).json()["state"]
    assert state[k] == {"answer": "paid", "note": "by card", "sent": date.today().isoformat()}
    assert c.get("/api/demo/checks?year=2026", headers=headers("bob@x.be")).json()["state"] == {}
    put({"keys": [k], "sent": False, "answer": None, "note": None})
    assert c.get("/api/demo/checks?year=2026", headers=headers("ann@x.be")).json()["state"] == {}


def test_duplicates_are_compared_on_the_documents(monkeypatch, tmp_path):
    fake = FakeLLM({"same": True, "why": "Same number DZ 2026/118", "confidence": "high"})
    c = client(monkeypatch, tmp_path, fake)
    res = c.post("/api/demo/ai/duplicates?year=2026", headers=headers("ann@x.be", post=True)).json()
    (k, verdict), = res["verdicts"].items()
    assert verdict == {"same": True, "why": "Same number DZ 2026/118", "confidence": "high"}
    assert len(fake.calls[0]["images"]) == 2 and fake.calls[0]["feature"] == "accounting_duplicates"


def test_review_flags_odd_bookings_and_is_kept(monkeypatch, tmp_path):
    fake = FakeLLM()
    c = client(monkeypatch, tmp_path, fake)
    groups = main.checks.booking_groups(main.year_lines("demo", date.today().year),
                                        {k: reports.clean_name(v) for k, v in main.account_names("demo").items()})
    laptop = next(g for g in groups if g["who"] == "Coolblue")
    fake.json_value = {"flags": [
        {"key": laptop["key"], "suggest": "616000", "why": "A laptop, not a phone cost", "confidence": "high"},
        {"key": "made-up", "why": "x"},
    ]}
    year = date.today().year
    res = c.post(f"/api/demo/ai/review?year={year}", headers=headers("ann@x.be", post=True)).json()
    (check,) = res["checks"]
    assert check["owner"] == "accountant" and check["kind"] == "question" and check["source"] == "ai"
    (item,) = check["items"]
    assert item["key"] == laptop["key"] and "should it be" not in item["mail"]  # same account is no suggestion
    assert '"groups"' in fake.calls[0]["prompt"] and fake.calls[0]["feature"] == "accounting_review"
    again = c.get(f"/api/demo/checks?year={year}", headers=headers("ann@x.be")).json()
    assert "ai-review" in [ch["id"] for ch in again["checks"]] and again["reviewedAt"]


def test_questions_are_answered_from_computed_figures(monkeypatch, tmp_path):
    fake = FakeLLM(text_value="Your costs rose because of rent.")
    c = client(monkeypatch, tmp_path, fake)
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, {"role": "system", "content": "x"}]
    res = c.post("/api/demo/ai/ask", headers=headers("ann@x.be", post=True),
                 json={"question": "Why are costs up?", "year": 2026, "history": history})
    assert res.json()["answer"] == "Your costs rose because of rent."
    messages = fake.calls[0]["messages"]
    assert messages[0]["role"] == "system" and '"resultsByYear"' in messages[0]["content"]
    assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]  # the injected system turn is dropped
    assert c.post("/api/demo/ai/ask", headers=headers("ann@x.be", post=True), json={"question": " "}).status_code == 400


class DutchLedger:
    """A tiny Dutch chart: own codes that mean nothing to the Belgian reports."""

    platform, can_upload = "exact", False

    def companies(self):
        return [{"id": "c1", "name": "BV NL", "start": "2025-01-01"}]

    def account_names(self, company):
        return {"8000": "Omzet", "4300": "Huur", "4500": "Brandstof", "1100": "ING zakelijk",
                "1600": "Crediteuren", "1610": "Crediteuren buitenland", "9100": "Vennootschapsbelasting"}

    def balances(self, company, on):
        return [{"code": "8000", "name": "Omzet", "amount": -1000.0}, {"code": "4300", "name": "Huur", "amount": 200.0},
                {"code": "4500", "name": "Brandstof", "amount": 50.0}, {"code": "1100", "name": "ING zakelijk", "amount": 900.0},
                {"code": "1600", "name": "Crediteuren", "amount": -30.0},
                {"code": "1610", "name": "Crediteuren buitenland", "amount": -20.0},
                {"code": "9100", "name": "Vennootschapsbelasting", "amount": 100.0}]

    def lines(self, company, start, end):
        return [{"account": "1100", "date": "2025-05-01", "description": "x", "amount": 10.0, "contact": "", "document": "",
                 "entry": "e1"}]


MAPPING = {"c1": {"8000": "revenue", "4300": "rent", "4500": "car", "1100": "bank", "1600": "suppliers",
                  "1610": "suppliers", "9100": "corporate_tax"}}


def test_mapped_dutch_chart_reports_like_a_belgian_one():
    ledger = chartmap.MappedLedger(DutchLedger(), MAPPING)
    result = reports.income_and_expenses({2025: ledger.balances("c1", date(2025, 12, 31))})
    totals = result["totals"]
    assert totals["income"][2025] == 1000 and totals["expenses"][2025] == 250 and totals["tax"][2025] == 100
    categories = {e["category"]: e for e in result["expenses"]}
    assert set(categories) == {"Rent & leasing", "Company car"}
    keys = reports.key_balances(ledger.balances("c1", date(2025, 12, 31)))
    assert sum(b["amount"] for b in keys["bank"]) == 900
    # Two supplier accounts become the one Belgian suppliers account.
    assert [r["amount"] for r in ledger.balances("c1", date(2025, 12, 31)) if r["code"] == "440000"] == [-50.0]
    shown = chartmap.unmap(result)
    assert [a["code"] for a in shown["expenses"][0]["accounts"]] in (["4300"], ["4500"])
    assert chartmap.unmap({"text": "parked on 550~1100 ING"}) == {"text": "parked on 1100 ING"}
    # A company without a mapping is left alone.
    assert chartmap.MappedLedger(DutchLedger(), {}).balances("c1", date(2025, 12, 31))[0]["code"] == "8000"


def test_chart_mapping_is_proposed_then_saved(monkeypatch, tmp_path):
    fake = FakeLLM({"accounts": [{"code": "8000", "role": "revenue"}, {"code": "4300", "role": "nonsense"}]})

    monkeypatch.setattr(ai, "llm", fake)
    ai_map = ai.map_chart({"8000": "Omzet", "4300": "Huur"}, user="u")
    assert ai_map == {"8000": "revenue", "4300": "balance"}  # unknown roles fall back
    assert fake.calls[0]["feature"] == "accounting_chart_map"
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    connections.save_chart_mapping("ann@x.be", "c1", {"8000": "revenue"})
    connections.save_chart_mapping("ann@x.be", "c2", {"1": "bank"})
    assert connections.chart_mappings("ann@x.be") == {"c1": {"8000": "revenue"}, "c2": {"1": "bank"}}
    connections.save_chart_mapping("ann@x.be", "c1", {})
    assert connections.chart_mappings("ann@x.be") == {"c2": {"1": "bank"}}


def test_usage_route_for_the_platform(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setenv("LFD_USAGE_KEY", "uk")
    ai.store.record(Usage(feature="accounting_question", model="gpt-5-mini", cost_usd=0.002))
    gate = {"x-private-gate": GATE}
    assert c.get("/api/v1/internal/llm-usage?days=1", headers=gate).status_code == 403
    res = c.get("/api/v1/internal/llm-usage?days=1", headers={**gate, "x-usage-key": "uk"})
    assert res.status_code == 200 and res.json()["app"] == "accounting"
    assert any(r["feature"] == "accounting_question" for r in res.json()["rows"])
    assert c.get("/api/v1/internal/llm-usage", headers={"x-usage-key": "uk"}).status_code == 403  # the gate first


def test_a_sales_invoice_is_read_for_its_customer():
    from app import ai

    assert "sales invoice" in ai.SALES_PROMPT and "the customer's name" in ai.SALES_PROMPT and "sold" in ai.SALES_PROMPT
    assert "seller" not in ai.SALES_PROMPT and "bought" not in ai.SALES_PROMPT
