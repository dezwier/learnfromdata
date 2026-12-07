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


def test_pdf_opens_inline(monkeypatch):
    res = client_for(monkeypatch, FileLedger(b"%PDF-1.4 ...")).get("/api/adm/documents/doc-1")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.headers["content-disposition"] == "inline; filename*=UTF-8''invoice.pdf"
    assert "content-security-policy" not in res.headers  # Chrome shows no PDF in a sandbox
    assert res.headers["x-content-type-options"] == "nosniff"


def test_xml_never_runs_scripts_on_the_site(monkeypatch):
    res = client_for(monkeypatch, FileLedger(b"<?xml version='1.0'?><Invoice/>")).get("/api/adm/documents/doc-1")
    assert res.headers["content-security-policy"] == "sandbox"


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


def test_preview_renders_pages(monkeypatch):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (3000, 1000), "white").save(buf, "PNG")
    res = client_for(monkeypatch, FileLedger(buf.getvalue())).get("/api/adm/documents/doc-1/preview")
    body = res.json()
    assert res.status_code == 200 and len(body["pages"]) == 1 and body["more"] == 0
    assert body["pages"][0].startswith("data:image/jpeg;base64,")
    page = Image.open(io.BytesIO(__import__("base64").b64decode(body["pages"][0].split(",", 1)[1])))
    assert page.size == (1400, 467)


def test_preview_of_xml_is_text_and_unknown_is_empty(monkeypatch):
    xml = client_for(monkeypatch, FileLedger(b"<?xml version='1.0'?><Invoice/>")).get("/api/adm/documents/d/preview").json()
    assert xml == {"pages": [], "more": 0, "text": "<?xml version='1.0'?><Invoice/>"}
    heic = client_for(monkeypatch, FileLedger(b"\x00\x00ftypheic", "a.heic")).get("/api/adm/documents/d/preview").json()
    assert heic == {"pages": [], "more": 0, "text": ""}


def test_preview_renders_every_pdf_page(monkeypatch):
    import io

    from PIL import Image

    buf = io.BytesIO()
    pages = [Image.new("RGB", (600, 800), c) for c in ("white", "gray")]
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:])
    body = client_for(monkeypatch, FileLedger(buf.getvalue())).get("/api/adm/documents/d/preview").json()
    assert len(body["pages"]) == 2 and body["text"] == ""
