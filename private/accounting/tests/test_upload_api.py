from app import main
from fastapi.testclient import TestClient


class FakeLedger:
    platform = "yuki"
    can_upload = True

    def __init__(self):
        self.uploads = []

    def payment_methods(self):
        return [{"id": 10, "name": "Privé betaald (onkosten nota)"}, {"id": 4, "name": "Bancontact"}]

    def upload(self, admin_id, name, data, amount, method, remarks, kind="purchase"):
        self.uploads.append((admin_id, name, data, amount, method, remarks) + ((kind,) if kind != "purchase" else ()))
        return "doc-1"


def setup(monkeypatch, write=True):
    fake = FakeLedger()
    monkeypatch.setattr(main, "resolve_viewer", lambda request: main.Viewer("me@example.com", fake, "connected", write))
    main.clear_cache(everyone=True)
    return fake, TestClient(main.app)


def test_upload_defaults_to_private_payment(monkeypatch):
    fake, client = setup(monkeypatch)
    res = client.post("/api/adm/upload", files={"file": ("../bon.pdf", b"%PDF", "application/pdf")},
                      data={"amount": "88", "remarks": " via RC "})
    assert res.status_code == 200, res.text
    assert fake.uploads == [("adm", "bon.pdf", b"%PDF", 88.0, 10, "via RC")]


def test_upload_a_sales_invoice(monkeypatch):
    fake, client = setup(monkeypatch)
    pdf = {"file": ("factuur-12.pdf", b"%PDF", "application/pdf")}
    # No payment method to choose: whatever the page sends is left out.
    res = client.post("/api/adm/upload", files=pdf, data={"amount": "1210", "kind": "sales", "paymentMethod": "99"})
    assert res.status_code == 200, res.text
    assert fake.uploads == [("adm", "factuur-12.pdf", b"%PDF", 1210.0, 0, "", "sales")]
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "5", "kind": "other"}).status_code == 400
    # A payment going out is never for a sales invoice.
    bad = client.post("/api/adm/upload", files=pdf, data={"amount": "5", "kind": "sales", "match": "bank:aaaaaaaaaaaa"})
    assert bad.status_code == 400 and len(fake.uploads) == 1


def test_upload_rejects_bad_input(monkeypatch):
    fake, client = setup(monkeypatch)
    pdf = {"file": ("bon.pdf", b"%PDF", "application/pdf")}
    assert client.post("/api/adm/upload", files={"file": ("x.exe", b"MZ")}, data={"amount": "1"}).status_code == 400
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "0"}).status_code == 400
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "5", "paymentMethod": "99"}).status_code == 400
    assert client.post("/api/adm/upload", files={"file": ("e.pdf", b"")}, data={"amount": "5"}).status_code == 400
    assert fake.uploads == []


def test_gate_secret_required_when_set(monkeypatch):
    from app import main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    c = TestClient(main.app)
    assert c.get("/api/config").status_code == 403
    assert c.get("/api/config", headers={"x-private-gate": "wrong"}).status_code == 403
    assert c.get("/api/config", headers={"x-private-gate": "s3cret"}).status_code == 200
    assert c.get("/health").text == "ok"


def test_changes_only_from_the_private_origin(monkeypatch):
    from app import main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    c = TestClient(main.app)
    gate = {"x-private-gate": "s3cret"}
    for origin in (None, "https://learnfromdata.ai", "https://evil.example"):
        headers = {**gate, **({"origin": origin} if origin else {})}
        assert c.post("/api/upload", headers=headers).status_code == 403
    assert c.post("/api/upload", headers={**gate, "origin": main.PRIVATE_ORIGIN}).status_code != 403


def test_documents_in_folder_skips_overlapping_pages(monkeypatch):
    from datetime import date

    from app.yuki import YukiClient

    docs = [{"ID": f"d{i}"} for i in range(150)]
    yc = YukiClient("key")
    # 1-based startRecord: each later page repeats the last document of the previous one.
    monkeypatch.setattr(yc, "call", lambda service, operation, **p: docs[max(p["startRecord"] - 1, 0):][:p["numberOfRecords"]])
    monkeypatch.setattr("app.yuki.rows_from", lambda x: x)
    got = yc.documents_in_folder(1, date(2026, 1, 1), date(2026, 12, 31))
    assert [d["ID"] for d in got] == [d["ID"] for d in docs]


def test_upload_needs_write_access(monkeypatch):
    fake, client = setup(monkeypatch, write=False)
    res = client.post("/api/adm/upload", files={"file": ("bon.pdf", b"%PDF", "application/pdf")}, data={"amount": "5"})
    assert res.status_code == 403 and fake.uploads == []


def test_large_phone_photo_is_shrunk_before_upload(monkeypatch):
    import io
    import os

    from PIL import Image

    fake, client = setup(monkeypatch)
    buf = io.BytesIO()
    Image.frombytes("RGB", (4032, 3024), os.urandom(4032 * 3024 * 3)).save(buf, "JPEG", quality=95)
    assert buf.tell() > 1_000_000
    res = client.post("/api/adm/upload", files={"file": ("IMG_6574.jpeg", buf.getvalue(), "image/jpeg")},
                      data={"amount": "64"})
    assert res.status_code == 200, res.text
    _, name, data, *_ = fake.uploads[0]
    assert name == "IMG_6574.jpg" and len(data) < buf.tell()
    assert max(Image.open(io.BytesIO(data)).size) == 2400


def test_unexpected_error_explains_itself(monkeypatch):
    fake, client = setup(monkeypatch)

    def boom(*a):
        raise RuntimeError("disk full")

    fake.upload = boom
    client = TestClient(main.app, raise_server_exceptions=False)
    res = client.post("/api/adm/upload", files={"file": ("bon.pdf", b"%PDF", "application/pdf")}, data={"amount": "5"})
    assert res.status_code == 500 and "disk full" in res.json()["detail"]


def test_upload_for_a_payment_remembers_the_match(monkeypatch, tmp_path):
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    pdf = {"file": ("tank.pdf", b"%PDF", "application/pdf")}
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "5", "match": "../x"}).status_code == 400
    res = client.post("/api/adm/upload", files=pdf, data={"amount": "68.4", "match": "bank:aaaaaaaaaaaa"})
    assert res.status_code == 200, res.text
    m = connections.payment_matches("me@example.com", "adm")["bank:aaaaaaaaaaaa"]
    assert (m["fileName"], m["doc"], m["amount"]) == ("tank.pdf", "doc-1", 68.4)
    assert connections.payment_matches("me@example.com", "other") == {}
    assert client.delete("/api/adm/matches/bank:aaaaaaaaaaaa").status_code == 200
    assert connections.payment_matches("me@example.com", "adm") == {}


def test_link_a_payment_to_a_document_in_the_books(monkeypatch, tmp_path):
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [
        {"kind": "purchase", "id": "d1", "file": "d1", "contact": "Far", "reference": "1", "date": "2026-03-01",
         "amount": 68.4, "open": 68.4, "status": "overdue"},
        {"kind": "purchase", "id": "d2", "file": "d2", "contact": "", "reference": "", "date": "2026-11-20",
         "amount": 68.4, "open": 68.4, "status": "pending"},
        {"kind": "purchase", "id": "d3", "file": "d3", "contact": "Paid", "reference": "", "date": "2026-11-18",
         "amount": 68.4, "open": 0, "status": "paid"},
        {"kind": "purchase", "id": "d4", "file": "d4", "contact": "Other", "reference": "", "date": "2026-11-18",
         "amount": 10.0, "open": 10.0, "status": "open"},
        {"kind": "purchase", "id": "d5", "file": "d5", "contact": "Credit", "reference": "", "date": "2026-11-18",
         "amount": -68.4, "open": -68.4, "status": "open"},
    ]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    got = client.get("/api/adm/match-candidates", params={"day": "2026-11-18", "amount": "-68.4"}).json()["candidates"]
    assert [c["id"] for c in got] == ["d2", "d1", "d4"]  # same amount and nearest first; paid ones left out
    assert got[0]["same"] and not got[2]["same"]
    assert client.post("/api/adm/matches", json={"line": "bank:aaaaaaaaaaaa", "doc": "d3", "day": "2026-11-18"}).status_code == 404
    res = client.post("/api/adm/matches", json={"line": "bank:aaaaaaaaaaaa", "doc": "d1", "day": "2026-11-18"})
    assert res.status_code == 200, res.text
    m = connections.payment_matches("me@example.com", "adm")["bank:aaaaaaaaaaaa"]
    assert (m["fileName"], m["doc"], m["how"]) == ("Far · 1", "d1", "invoice")
    # a document matched once is not offered for another payment
    got = client.get("/api/adm/match-candidates", params={"day": "2026-11-18", "amount": "-68.4"}).json()["candidates"]
    assert "d1" not in [c["id"] for c in got]


def test_the_books_overrule_a_link_and_an_invoice_lists_its_payments(monkeypatch, tmp_path):
    from app import connections, reports

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    invoice = {"kind": "purchase", "id": "d1", "file": "d1", "contact": "Apidura", "reference": "7", "date": "2026-03-01",
               "amount": 50.0, "open": 50.0, "status": "overdue"}
    lines = [
        {"id": "aaaaaaaaaaaa", "date": "2026-03-05", "amount": -50.0, "summary": "APIDURA", "contact": "", "status": "unmatched"},
        {"id": "bbbbbbbbbbbb", "date": "2026-02-01", "amount": -50.0, "summary": "Older", "contact": "", "status": "unknown"},
        {"id": "cccccccccccc", "date": "2026-03-05", "amount": -50.0, "summary": "Booked", "contact": "", "status": "booked"},
        {"id": "dddddddddddd", "date": "2026-03-05", "amount": 50.0, "summary": "Money in", "contact": "", "status": "unmatched"},
    ]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: [invoice] if year == 2026 else [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    monkeypatch.setattr(reports, "bank_lines", lambda l, n: [dict(x) for x in lines] if l else [])
    monkeypatch.setattr(reports, "link_invoices", lambda l, rows: None)
    monkeypatch.setattr(main, "year_lines", lambda admin, year: ["2026"] if year == 2026 else [])
    got = client.get("/api/adm/payment-candidates", params={"day": "2026-03-01", "amount": "50"}).json()["candidates"]
    assert [c["line"] for c in got] == ["bank:aaaaaaaaaaaa", "bank:bbbbbbbbbbbb"]  # nearest first; booked and money in left out
    res = client.post("/api/adm/matches", json={"line": "bank:aaaaaaaaaaaa", "doc": "d1", "day": "2026-03-05",
                                                "amount": -50, "text": "APIDURA"})
    assert res.status_code == 200, res.text
    inv = client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]
    assert inv["matched"]["payment"] == {"date": "2026-03-05", "amount": -50.0, "text": "APIDURA"}
    # A payment you linked still shows among the candidates, saying so: linking it again moves it.
    got = client.get("/api/adm/payment-candidates", params={"day": "2026-03-01", "amount": "50"}).json()["candidates"]
    assert got[0]["line"] == "bank:aaaaaaaaaaaa" and got[0]["yours"] == "linked by you to Apidura · 7"
    assert got[1]["yours"] is None
    # The accountant links them in Yuki: the invoice is paid, and the link no longer shows.
    invoice.update(status="paid", open=0)
    assert "matched" not in client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]
    assert main.active_matches("adm") == {}
    # The books won: the link is gone for good, also when the invoice shows as open again later.
    assert connections.payment_matches("me@example.com", "adm") == {}
    invoice.update(status="overdue", open=50.0)
    assert "matched" not in client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]


def test_page_and_script_are_revalidated(monkeypatch):
    c = TestClient(main.app)
    assert c.get("/").headers["cache-control"] == "no-cache"
    assert c.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_say_an_invoice_was_paid_privately(monkeypatch, tmp_path):
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    invoice = {"kind": "purchase", "id": "d1", "file": "d1", "contact": "Coolblue", "reference": "9", "date": "2026-05-01",
               "amount": 99.0, "open": 99.0, "status": "overdue"}
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: [invoice] if year == 2026 else [])
    body = {"doc": "d1", "day": "2026-05-01", "how": "private"}
    assert client.post("/api/adm/invoice-paid", json={**body, "how": "gift"}).status_code == 400
    assert client.post("/api/adm/matches", json={"line": "bank:aaaaaaaaaaaa", "doc": "d1", "day": "2026-05-03",
                                                 "amount": -99, "text": "x"}).status_code == 200
    assert client.post("/api/adm/invoice-paid", json=body).status_code == 200
    (line, m), = connections.payment_matches("me@example.com", "adm").items()  # it replaced the bank link
    assert line.startswith("paid:") and m["how"] == "private" and m["payment"]["amount"] == 99.0
    assert client.delete(f"/api/adm/matches/{line}").status_code == 200


def test_a_link_on_a_payment_the_books_placed_is_deleted(monkeypatch, tmp_path):
    from datetime import date

    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    year = date.today().year
    pay = {"date": f"{year}-01-05", "amount": 30.0, "text": "Apidura"}
    connections.save_payment_match("me@example.com", "adm", "aaaaaaaaaaaa", "Apidura · 7", "", 30.0, "invoice", payment=pay)
    connections.save_payment_match("me@example.com", "adm", "bbbbbbbbbbbb", "Bol · 8", "", 20.0, "invoice", payment=pay)
    listed = [{"id": "purchase-no-invoice", "owner": "you", "title": "t", "amount": 30.0,
               "items": [{"key": "aaaaaaaaaaaa", "line": "aaaaaaaaaaaa", "date": pay["date"], "text": "Apidura", "amount": 30.0}]}]
    monkeypatch.setattr(main, "computed_checks", lambda admin, y: listed)
    monkeypatch.setattr(main, "invoice_rows", lambda admin, y: [])
    monkeypatch.setattr(main, "year_lines", lambda admin, y: [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    got = client.get("/api/adm/checks", params={"year": year}).json()
    assert [i["line"] for c in got["checks"] if c["id"] == "matched-by-you" for i in c["items"]] == ["aaaaaaaaaaaa"]
    assert set(connections.payment_matches("me@example.com", "adm")) == {"aaaaaaaaaaaa"}


def test_what_you_added_changes_the_numbers(monkeypatch, tmp_path):
    from app import connections, reports

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [
        {"kind": "purchase", "id": "d1", "file": "d1", "contact": "Colruyt", "reference": "", "date": "2026-04-02",
         "amount": 121.0, "open": 121.0, "status": "pending"},
        {"kind": "purchase", "id": "d2", "file": "d2", "contact": "Coolblue", "reference": "9", "date": "2026-05-01",
         "amount": 99.0, "open": 99.0, "status": "overdue"},
    ]
    lines = [{"id": "aaaaaaaaaaaa", "date": "2026-04-03", "amount": -121.0, "summary": "COLRUYT", "contact": "", "status": "unmatched"},
             {"id": "bbbbbbbbbbbb", "date": "2026-06-10", "amount": -40.0, "summary": "ZARA", "contact": "", "status": "unmatched"}]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    monkeypatch.setattr(reports, "bank_lines", lambda l, n: [dict(x) for x in lines] if l else [])
    monkeypatch.setattr(reports, "link_invoices", lambda l, rows: None)
    monkeypatch.setattr(main, "year_lines", lambda admin, year: ["2026"] if year == 2026 else [])
    assert client.get("/api/adm/user-layer").json() == {"expenses": [], "rc": [], "lines": [], "dropped": [], "currency": []}
    # A bank line linked to an invoice not booked yet, an open invoice paid privately, a private bank line.
    assert client.post("/api/adm/matches", json={"line": "bank:aaaaaaaaaaaa", "doc": "d1", "day": "2026-04-03",
                                                 "amount": -121, "text": "COLRUYT"}).status_code == 200
    assert client.post("/api/adm/invoice-paid", json={"doc": "d2", "day": "2026-05-01", "how": "private"}).status_code == 200
    assert client.post("/api/adm/not-business", json={"line": "paid:aaaaaaaaaaaa", "day": "2026-06-10", "amount": -40}).status_code == 400
    assert client.post("/api/adm/not-business", json={"line": "bank:bbbbbbbbbbbb", "day": "2026-06-10",
                                                      "amount": -40, "text": "ZARA"}).status_code == 200
    got = client.get("/api/adm/user-layer").json()
    # Only the invoice not booked yet costs extra (the open one is in the books already), in full while
    # its VAT is unknown.
    assert [(e["doc"], e["date"], e["net"], e["vat"]) for e in got["expenses"]] == [("d1", "2026-04-02", 121.0, None)]
    # Your current account: the company owes you the invoice you paid, you owe it the private payment.
    assert sorted((e["date"], e["amount"]) for e in got["rc"]) == [("2026-05-01", 99.0), ("2026-06-10", -40.0)]
    assert sorted(got["lines"]) == ["bank:aaaaaaaaaaaa", "bank:bbbbbbbbbbbb"]
    # The VAT, typed: the invoice then counts without it; null forgets it.
    assert client.post("/api/adm/documents/d1/vat", json={"vat": "x"}).status_code == 400
    assert client.post("/api/adm/documents/d1/vat", json={"vat": 21}).json() == {"ok": True, "vat": 21.0, "source": "you"}
    assert client.get("/api/adm/user-layer").json()["expenses"][0]["net"] == 100.0
    assert client.post("/api/adm/documents/d1/vat", json={"vat": None}).json()["vat"] is None
    assert client.get("/api/adm/user-layer").json()["expenses"][0]["net"] == 121.0
    # Booked in Yuki: the private bank line is gone from what you added.
    lines[1]["status"] = "booked"
    assert client.get("/api/adm/user-layer").json()["lines"] == ["bank:aaaaaaaaaaaa"]
    assert "bank:bbbbbbbbbbbb" not in connections.payment_matches("me@example.com", "adm")


def test_vat_read_by_the_ai(monkeypatch, tmp_path):
    from app import ai

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake = FakeLedger()
    fake.document_file = lambda admin, doc: {"name": "bon.pdf", "data": b"%PDF"}
    monkeypatch.setattr(main, "resolve_viewer", lambda request: main.Viewer("me@example.com", fake, "connected", True, ai=True))
    monkeypatch.setattr(main, "_ai_viewer", lambda: main.viewer())
    monkeypatch.setattr(ai, "read_receipt", lambda name, data, user: {"vat": 1.33})
    client = TestClient(main.app)
    assert client.post("/api/adm/documents/d1/vat", json={"ai": True}).json() == {"ok": True, "vat": 1.33, "source": "ai"}
    monkeypatch.setattr(ai, "read_receipt", lambda name, data, user: {"vat": None})
    assert client.post("/api/adm/documents/d1/vat", json={"ai": True}).status_code == 422


def test_drop_an_invoice(monkeypatch, tmp_path):
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [{"kind": "purchase", "id": "d1", "file": "d1", "contact": "Zara", "reference": "4", "date": "2026-06-02",
             "amount": 60.5, "open": 60.5, "status": "open"}]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    monkeypatch.setattr(main, "year_lines", lambda admin, year: [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    assert client.post("/api/adm/invoice-paid", json={"doc": "d1", "day": "2026-06-02", "how": "private"}).status_code == 200
    assert client.post("/api/adm/invoice-drop", json={"doc": "d1", "day": "2026-06-02"}).status_code == 200
    (line, m), = connections.payment_matches("me@example.com", "adm").items()  # it replaced how it was paid
    assert line.startswith("drop:") and m["how"] == "drop"
    got = client.get("/api/adm/user-layer").json()
    assert got["rc"] == [] and [(d["doc"], d["booked"], d["net"]) for d in got["dropped"]] == [("d1", True, 60.5)]
    assert client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]["matched"]["how"] == "drop"
    # The accountant removed it from the books: the drop is done, and goes.
    docs.clear()
    assert client.get("/api/adm/user-layer").json()["dropped"] == []
    assert connections.payment_matches("me@example.com", "adm") == {}



def test_clear_what_you_added(monkeypatch, tmp_path):
    """Settings counts what you added for these books; clearing forgets it, the books untouched."""
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [{"kind": "purchase", "id": "d1", "file": "d1", "contact": "Zara", "reference": "4", "date": "2026-06-02",
             "amount": 60.5, "open": 60.5, "status": "open"}]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    monkeypatch.setattr(main, "year_lines", lambda admin, year: [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    assert client.post("/api/adm/invoice-paid", json={"doc": "d1", "day": "2026-06-02", "how": "private"}).status_code == 200
    got = client.get("/api/adm/user-layer/counts").json()
    assert got["paid"] == 1 and got["links"] == got["dropped"] == got["private"] == 0
    assert client.delete("/api/adm/user-layer").status_code == 200
    assert connections.payment_matches("me@example.com", "adm") == {}
    assert sum(client.get("/api/adm/user-layer/counts").json().values()) == 0
    assert client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0].get("matched") is None


def test_paid_privately_for_a_booked_invoice_without_a_file(monkeypatch, tmp_path):
    """A booked invoice may have no file in the books: it is named by its id, and Invoices shows it
    paid privately. One saved before that, without a name, is found again by its key."""
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [{"kind": "purchase", "id": f"d{i}", "file": "", "contact": "Zara", "reference": str(i), "date": "2026-06-02",
             "amount": 60.5, "open": 60.5, "status": "overdue"} for i in (1, 2)]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    monkeypatch.setattr(main, "year_lines", lambda admin, year: [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    assert client.post("/api/adm/invoice-paid", json={"doc": "d1", "day": "2026-06-02", "how": "private"}).status_code == 200
    connections.save_payment_match("me@example.com", "adm", "paid:" + main._doc_line_key("d2"), "Zara · 2", "", 60.5, "private",
                                   payment={"date": "2026-06-02", "amount": 60.5, "text": ""})
    rows = client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"]
    assert [r.get("matched", {}).get("how") for r in rows] == ["private", "private"]
    assert {m["doc"] for m in connections.payment_matches("me@example.com", "adm").values()} == {"d1", "d2"}


def test_wrong_currency(monkeypatch, tmp_path):
    """A booked invoice in zloty, booked as euro: its own point first on Checks and in the mail, next
    to how it was paid, and gone once the booking differs from the invoice's amount."""
    from app import connections

    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    fake, client = setup(monkeypatch)
    docs = [{"kind": "purchase", "id": "t1", "file": "t1", "contact": "Tesla", "reference": "9", "date": "2026-06-02",
             "amount": 108.0, "open": 108.0, "status": "overdue"}]
    monkeypatch.setattr(main, "invoice_rows", lambda admin, year: docs if year == 2026 else [])
    monkeypatch.setattr(main, "year_lines", lambda admin, year: [])
    monkeypatch.setattr(main, "account_names", lambda admin: {})
    monkeypatch.setattr(main, "computed_checks", lambda admin, year: [])
    assert client.post("/api/adm/invoice-currency", json={"doc": "t1", "day": "2026-06-02", "currency": "eur"}).status_code == 400
    assert client.post("/api/adm/invoice-currency", json={"doc": "t1", "day": "2026-06-02", "currency": "pln"}).status_code == 200
    assert client.post("/api/adm/invoice-paid", json={"doc": "t1", "day": "2026-06-02", "how": "private"}).status_code == 200
    row = client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]
    assert row["wrongCurrency"]["currency"] == "PLN" and row["matched"]["how"] == "private"  # both kept
    cards = client.get("/api/adm/checks", params={"year": 2026}).json()["checks"]
    card = next(c for c in cards if c["id"] == "wrong-currency")
    assert card["items"][0]["mail"] == "Tesla · 9 (2/6/26): 108,00 PLN, booked as € 108,00"
    monkeypatch.setattr(main.fx, "rate", lambda cur, day: 0.2333 if cur == "PLN" else None)
    got = client.get("/api/adm/user-layer").json()
    assert got["expenses"] == [] and not [r for r in got["rc"] if r["line"].startswith("fx:")]  # open: not on the current account
    (e,) = got["currency"]
    assert (e["eur"], e["diff"], e["open"], e["openDiff"]) == (25.2, 82.8, 25.2, 82.8)
    assert client.get("/api/adm/user-layer/counts").json()["currency"] == 1
    docs[0] = {**docs[0], "status": "paid", "open": 0.0}  # paid: it stays, the difference is for the current account
    cards = client.get("/api/adm/checks", params={"year": 2026}).json()["checks"]
    item = next(c for c in cards if c["id"] == "wrong-currency")["items"][0]
    assert item["mail"].endswith("booked as € 108,00, paid: the difference on my current account")
    assert client.get("/api/adm/user-layer").json()["rc"] == [
        {"line": e["line"], "date": "2026-06-02", "amount": -82.8, "text": "Tesla · 9: in PLN, booked as euro"}]
    # The accountant booked it again in euro: the invoice's own amount differs from the booking now.
    docs[0] = {**docs[0], "amount": 25.2, "foreign": {"amount": 108.0}}
    assert "wrongCurrency" not in client.get("/api/adm/invoices", params={"year": 2026}).json()["invoices"][0]
    assert connections.payment_matches("me@example.com", "adm") == {}  # paid in the books: that went as well
