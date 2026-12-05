"""Visitors see the demo; signed-in users see their own Yuki, stored encrypted."""

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app import connections, main
from app.yuki import YukiClient

GATE = "gate"
ORIGIN = {"origin": "https://private.learnfromdata.ai"}


def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GATE_SECRET", GATE)
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    monkeypatch.setenv("ACCOUNTING_SECRET", Fernet.generate_key().decode())
    monkeypatch.delenv("YUKI_ACCESS_KEY", raising=False)
    main.clear_cache(everyone=True)
    return TestClient(main.app)


def headers(email=""):
    return {"x-private-gate": GATE, "x-user-email": email}


def test_visitor_sees_demo_company(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    me = c.get("/api/me", headers=headers()).json()
    assert me["mode"] == "demo" and not me["signedIn"] and me["loginUrl"]
    assert c.get("/api/administrations", headers=headers()).json()[0]["id"] == "demo"
    checks = c.get("/api/demo/checks?year=2026", headers=headers()).json()["checks"]
    assert any("booked twice" in ch["title"] for ch in checks)
    assert c.post("/api/connection", headers={**headers(), **ORIGIN}, json={"accessKey": "k"}).status_code == 401


def test_connect_stores_key_encrypted_and_switches_to_yuki(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setattr(YukiClient, "administrations", lambda self: [{"ID": "a1", "Name": "Acme BV"}])
    res = c.post("/api/connection", headers={**headers("Ann@x.be"), **ORIGIN},
                 json={"accessKey": "secret-key-123", "region": "be", "write": False})
    assert res.status_code == 200, res.text
    assert b"secret-key-123" not in (tmp_path / "a.db").read_bytes()
    me = c.get("/api/me", headers=headers("ann@x.be")).json()
    assert me["mode"] == "yuki" and me["write"] is False and me["company"] == "Acme BV"
    assert "secret-key-123" not in str(me)
    # Another user still sees the demo.
    assert c.get("/api/me", headers=headers("bob@x.be")).json()["mode"] == "demo"
    # Allow uploads, then disconnect.
    assert c.patch("/api/connection", headers={**headers("ann@x.be"), **ORIGIN}, json={"write": True}).json()["write"]
    assert c.get("/api/me", headers=headers("ann@x.be")).json()["write"] is True
    assert c.delete("/api/connection", headers={**headers("ann@x.be"), **ORIGIN}).status_code == 200
    assert connections.get("ann@x.be") is None


def test_bad_key_is_not_stored(monkeypatch, tmp_path):
    from app.yuki import YukiError

    c = client(monkeypatch, tmp_path)

    def refuse(self):
        raise YukiError("Authentication failed")

    monkeypatch.setattr(YukiClient, "administrations", refuse)
    res = c.post("/api/connection", headers={**headers("ann@x.be"), **ORIGIN}, json={"accessKey": "nope"})
    assert res.status_code == 400 and "did not accept" in res.json()["detail"]
    assert connections.get("ann@x.be") is None


def test_owner_falls_back_to_server_key(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setenv("YUKI_ACCESS_KEY", "owner-key")
    assert c.get("/api/me", headers=headers("dewaele.desire@gmail.com")).json()["mode"] == "owner"
    assert c.get("/api/me", headers=headers("someone@else.be")).json()["mode"] == "demo"


def test_owner_can_disconnect_and_go_back_to_server_key(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setenv("YUKI_ACCESS_KEY", "owner-key")
    monkeypatch.setattr(YukiClient, "administrations", lambda self: [{"ID": "a1", "Name": "Learnfromdata.ai"}])
    owner = headers("dewaele.desire@gmail.com")
    me = c.get("/api/me", headers=owner).json()
    assert me["mode"] == "owner" and me["company"] == "Learnfromdata.ai"
    assert c.delete("/api/connection", headers={**owner, **ORIGIN}).status_code == 200
    me = c.get("/api/me", headers=owner).json()
    assert me["mode"] == "demo" and me["serverKey"]
    assert c.delete("/api/connection", headers={**owner, **ORIGIN}).status_code == 200
    assert c.get("/api/me", headers=owner).json()["mode"] == "owner"
