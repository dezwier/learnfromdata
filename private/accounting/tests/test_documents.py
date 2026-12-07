"""Opening an invoice's own file (Invoices → View)."""

from app import main
from app.demo import DemoLedger
from fastapi.testclient import TestClient


class FileLedger:
    platform = "yuki"
    can_upload = False

    def __init__(self, data: bytes, name: str = ""):
        self.data, self.name = data, name

    def document_file(self, company, file):
        return {"name": self.name, "data": self.data}


def client_for(monkeypatch, led):
    monkeypatch.setattr(main, "resolve_viewer", lambda request: main.Viewer("me@example.com", led, "connected", False))
    return TestClient(main.app)


def test_pdf_opens_inline_and_sandboxed(monkeypatch):
    res = client_for(monkeypatch, FileLedger(b"%PDF-1.4 ...")).get("/api/adm/documents/doc-1")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.headers["content-disposition"] == "inline; filename*=UTF-8''invoice.pdf"
    assert res.headers["content-security-policy"] == "sandbox"
    assert res.headers["x-content-type-options"] == "nosniff"


def test_types_come_from_the_bytes():
    assert main.document_type("", b"\x89PNG\r\n")[0] == "image/png"
    assert main.document_type("", b"\xef\xbb\xbf<?xml version='1.0'?><Invoice/>")[0].startswith("text/xml")
    assert main.document_type("bon.heic", b"\x00\x00\x00\x18ftypheic") == ("application/octet-stream", ".heic")


def test_unknown_type_downloads_with_its_name(monkeypatch):
    res = client_for(monkeypatch, FileLedger(b"\x00\x00ftypheic", "bon é.heic")).get("/api/adm/documents/doc-1")
    assert res.headers["content-disposition"] == "attachment; filename*=UTF-8''bon%20%C3%A9.heic"


def test_odd_file_ids_are_refused(monkeypatch):
    c = client_for(monkeypatch, FileLedger(b"%PDF"))
    assert c.get("/api/adm/documents/a%20b").status_code == 404


def test_demo_invoices_have_a_file(monkeypatch):
    led = DemoLedger()
    c = client_for(monkeypatch, led)
    year = led.books.docs[0]["date"][:4]
    rows = c.get(f"/api/adm/invoices?year={year}").json()["invoices"]
    assert rows and all(r["file"] for r in rows)
    res = c.get(f"/api/adm/documents/{rows[0]['file']}")
    assert res.status_code == 200 and res.headers["content-type"] == "image/png"
    assert res.content.startswith(b"\x89PNG")
