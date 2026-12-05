from fastapi.testclient import TestClient

from app import main


class FakeClient:
    def __init__(self):
        self.uploads = []

    def payment_methods(self):
        return [{"ID": "10", "Description": "Privé betaald (onkosten nota)"}, {"ID": "4", "Description": "Bancontact"}]

    def upload_document(self, admin_id, name, data, amount, method, remarks):
        self.uploads.append((admin_id, name, data, amount, method, remarks))
        return "doc-1"


def setup(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(main, "get_client", lambda: fake)
    main.clear_cache()
    return fake, TestClient(main.app)


def test_upload_defaults_to_private_payment(monkeypatch):
    fake, client = setup(monkeypatch)
    res = client.post("/api/adm/upload", files={"file": ("../bon.pdf", b"%PDF", "application/pdf")},
                      data={"amount": "88", "remarks": " via RC "})
    assert res.status_code == 200, res.text
    assert fake.uploads == [("adm", "bon.pdf", b"%PDF", 88.0, 10, "via RC")]


def test_upload_rejects_bad_input(monkeypatch):
    fake, client = setup(monkeypatch)
    pdf = {"file": ("bon.pdf", b"%PDF", "application/pdf")}
    assert client.post("/api/adm/upload", files={"file": ("x.exe", b"MZ")}, data={"amount": "1"}).status_code == 400
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "0"}).status_code == 400
    assert client.post("/api/adm/upload", files=pdf, data={"amount": "5", "paymentMethod": "99"}).status_code == 400
    assert client.post("/api/adm/upload", files={"file": ("e.pdf", b"")}, data={"amount": "5"}).status_code == 400
    assert fake.uploads == []


def test_gate_secret_required_when_set(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    c = TestClient(main.app)
    assert c.get("/api/config").status_code == 403
    assert c.get("/api/config", headers={"x-private-gate": "wrong"}).status_code == 403
    assert c.get("/api/config", headers={"x-private-gate": "s3cret"}).status_code == 200
    assert c.get("/health").text == "ok"


def test_changes_only_from_the_private_origin(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    c = TestClient(main.app)
    gate = {"x-private-gate": "s3cret"}
    for origin in (None, "https://learnfromdata.ai", "https://evil.example"):
        headers = {**gate, **({"origin": origin} if origin else {})}
        assert c.post("/api/upload", headers=headers).status_code == 403
    assert c.post("/api/upload", headers={**gate, "origin": main.PRIVATE_ORIGIN}).status_code != 403


def test_documents_in_folder_skips_overlapping_pages(monkeypatch):
    from app import main as m

    docs = [{"ID": f"d{i}"} for i in range(150)]

    class Paging:
        def call(self, service, operation, **p):
            # 1-based startRecord: each later page repeats the last document of the previous one.
            s = max(p["startRecord"] - 1, 0)
            return docs[s:s + p["numberOfRecords"]]

    monkeypatch.setattr(m, "get_client", lambda: Paging())
    monkeypatch.setattr(m, "rows_from", lambda x: x)
    m.clear_cache()
    got = m.documents_in_folder(1, 2026)
    assert [d["ID"] for d in got] == [d["ID"] for d in docs]
