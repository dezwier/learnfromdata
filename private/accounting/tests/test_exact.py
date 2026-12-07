"""Exact Online adapter: OAuth tokens, paging and the mapping to the neutral shapes."""

import json
import time
from datetime import date
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from app import connections, exact, main
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def app_registration(monkeypatch):
    monkeypatch.setenv("EXACT_BE_CLIENT_ID", "cid")
    monkeypatch.setenv("EXACT_BE_CLIENT_SECRET", "csecret")


def ms(day: str) -> str:
    return f"/Date({int(time.mktime(time.strptime(day, '%Y-%m-%d')) + 7200) * 1000})/"


class FakeExact:
    """Answers like Exact Online; counts token refreshes."""

    def __init__(self):
        self.refreshes = 0
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.path
        if path == "/api/oauth2/token":
            form = parse_qs(request.content.decode())
            assert form["client_id"] == ["cid"] and form["client_secret"] == ["csecret"]
            self.refreshes += form["grant_type"] == ["refresh_token"]
            n = self.refreshes
            return httpx.Response(200, json={"access_token": f"a{n}", "refresh_token": f"r{n}", "expires_in": "600"})
        assert request.headers["authorization"].startswith("Bearer a")
        if path == "/api/v1/current/Me":
            return httpx.Response(200, json={"d": {"results": [{"CurrentDivision": 123}]}})
        if path == "/api/v1/123/system/Divisions":
            return httpx.Response(200, json={"d": {"results": [{"Code": 123, "Description": "Acme BV"}]}})
        if path == "/api/v1/123/financial/ReportingBalance":
            if request.url.params.get("$top"):
                return httpx.Response(200, json={"d": {"results": [{"ReportingYear": 2023}]}})
            return httpx.Response(200, json={"d": {"results": [
                {"GLAccountCode": "550000 ", "GLAccountDescription": "Bank", "Amount": 100.0},
                {"GLAccountCode": "550000 ", "GLAccountDescription": "Bank", "Amount": 50.5},
                {"GLAccountCode": "700000", "GLAccountDescription": "Omzet", "Amount": -150.5},
            ]}})
        if path == "/api/v1/123/bulk/Financial/TransactionLines":
            if not request.url.params.get("$skiptoken"):
                return httpx.Response(200, json={"d": {
                    "results": [{"Date": ms("2026-03-02"), "GLAccountCode": "550000", "Description": "SEPA 1",
                                 "AmountDC": -80.0, "AccountName": "", "EntryNumber": 7, "JournalCode": "20"}],
                    "__next": "https://start.exactonline.be/api/v1/123/bulk/Financial/TransactionLines?$skiptoken=x",
                }})
            return httpx.Response(200, json={"d": {"results": [
                {"Date": ms("2026-03-02"), "GLAccountCode": "440000", "Description": "Telenet", "AmountDC": 80.0,
                 "AccountName": "Telenet", "EntryNumber": 7, "JournalCode": "20"},
            ]}})
        if path == "/api/v1/123/purchaseentry/PurchaseEntries":
            return httpx.Response(200, json={"d": {"results": [
                {"Journal": "60", "EntryNumber": 3, "EntryDate": ms("2026-02-20"), "AmountDC": 80.0,
                 "Description": "Internet", "YourRef": "TN-1", "SupplierName": "Telenet"},
            ]}})
        if path == "/api/v1/123/read/financial/PayablesList":
            return httpx.Response(200, json={"d": {"results": [
                {"AccountName": "Telenet", "Amount": -80.0, "DueDate": ms("2026-03-20"), "YourRef": "TN-1",
                 "Description": "Internet", "EntryNumber": 3, "JournalCode": "60"},
            ]}})
        if path in ("/api/v1/123/salesentry/SalesEntries", "/api/v1/123/read/financial/ReceivablesList",
                    "/api/v1/123/financial/GLAccounts"):
            return httpx.Response(200, json={"d": {"results": []}})
        return httpx.Response(404, text=f"unexpected {path}")


def ledger(fake, tokens=None):
    saved = []
    client = exact.ExactClient("be", tokens or {"access_token": "a0", "refresh_token": "r0", "expires": time.time() + 600},
                               saved.append, transport=httpx.MockTransport(fake))
    return exact.ExactLedger(client), saved


def test_maps_exact_to_neutral_shapes():
    fake = FakeExact()
    led, _ = ledger(fake)
    assert led.companies() == [{"id": "123", "name": "Acme BV", "start": "2023-01-01"}]
    assert led.balances("123", date(2026, 3, 31)) == [
        {"code": "550000", "name": "Bank", "amount": 150.5}, {"code": "700000", "name": "Omzet", "amount": -150.5},
    ]
    lines = led.lines("123", date(2026, 1, 1), date(2026, 12, 31))  # two pages
    assert [(l["account"], l["date"], l["amount"], l["entry"]) for l in lines] == [
        ("550000", "2026-03-02", -80.0, "20-7"), ("440000", "2026-03-02", 80.0, "20-7"),
    ]
    doc = led.documents("123", "purchase", date(2026, 1, 1), date(2026, 12, 31))[0]
    assert doc == {"id": "60-3", "kind": "purchase", "date": "2026-02-20", "contact": "Telenet",
                   "subject": "Internet", "reference": "TN-1", "amount": 80.0, "file": ""}
    item = led.open_items("123", "purchase")[0]
    assert item["document"] == "60-3" and item["open"] == 80.0 and item["due"] == "2026-03-20"


def test_expired_token_is_refreshed_once_and_saved():
    fake = FakeExact()
    led, saved = ledger(fake, {"access_token": "old", "refresh_token": "r0", "expires": time.time() - 1})
    led.companies()
    assert fake.refreshes == 1 and saved[-1]["refresh_token"] == "r1"
    led.account_names  # the new token is used without another refresh
    assert fake.refreshes == 1


def test_connect_with_exact_signs_in_and_stores_tokens(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GATE_SECRET", "gate")
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    monkeypatch.setenv("ACCOUNTING_SECRET", Fernet.generate_key().decode())
    fake = FakeExact()
    real_client = httpx.Client

    def mocked(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fake)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mocked)
    c = TestClient(main.app)
    h = {"x-private-gate": "gate", "x-user-email": "ann@x.be", "origin": "https://private.learnfromdata.ai"}
    assert c.get("/api/me", headers=h).json()["exactRegions"] == ["be"]
    url = c.post("/api/exact/start", headers=h, json={"region": "be"}).json()["url"]
    q = parse_qs(urlsplit(url).query)
    assert url.startswith("https://start.exactonline.be/api/oauth2/auth") and q["client_id"] == ["cid"]
    # Someone else cannot finish Ann's sign-in.
    bad = c.get("/exact/callback", params={"code": "c", "state": q["state"][0]},
                headers={**h, "x-user-email": "bob@x.be"}, follow_redirects=False)
    assert bad.status_code == 400
    res = c.get("/exact/callback", params={"code": "c", "state": q["state"][0]}, headers=h, follow_redirects=False)
    assert res.status_code == 303
    conn = connections.get("ann@x.be")
    assert conn.platform == "exact" and conn.company == "Acme BV" and conn.secret["refresh_token"]
    assert b"refresh_token" not in (tmp_path / "a.db").read_bytes()
    me = c.get("/api/me", headers=h).json()
    assert me["platform"] == "exact" and me["mode"] == "connected" and not me["canUpload"]
    inv = c.get("/api/123/invoices?year=2026", headers=h).json()
    assert inv["purchase"]["unpaidCount"] == 1, inv
    assert json.loads(c.get("/api/administrations", headers=h).text)[0]["name"] == "Acme BV"


def test_document_file_downloads_the_attachment_on_exact_only():
    guid = "0f8fad5b-d9cb-469f-a165-70867728950e"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/123/documents/DocumentAttachments":
            assert request.url.params["$filter"] == f"Document eq guid'{guid}'"
            return httpx.Response(200, json={"d": {"results": [
                {"FileName": "factuur.pdf", "Url": "https://start.exactonline.be/docs/SysAttachment.aspx?ID=1"}]}})
        assert request.url.path == "/docs/SysAttachment.aspx"
        assert request.headers["authorization"] == "Bearer a0"
        return httpx.Response(200, content=b"%PDF-1.7")

    led, _ = ledger(handler)
    assert led.document_file("123", guid) == {"name": "factuur.pdf", "data": b"%PDF-1.7"}
    with pytest.raises(exact.ExactError, match="unknown"):
        led.document_file("123", "x' or 1 eq 1")
    with pytest.raises(exact.ExactError, match="not on Exact"):
        led.client.download("https://evil.example/steal")
