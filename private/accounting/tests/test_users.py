"""Visitors see the demo; signed-in users see their own Yuki, stored encrypted."""

from app import connections, main
from app.yuki import YukiClient
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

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
    assert me["mode"] == "connected" and me["platform"] == "yuki" and me["write"] is False and me["company"] == "Acme BV"
    assert "secret-key-123" not in str(me)
    # Another user still sees the demo.
    assert c.get("/api/me", headers=headers("bob@x.be")).json()["mode"] == "demo"
    # Changing access means disconnect, then connect again.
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


def test_server_key_is_never_used_online(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    monkeypatch.setenv("YUKI_ACCESS_KEY", "old-server-key")
    assert c.get("/api/me", headers=headers("dewaele.desire@gmail.com")).json()["mode"] == "demo"


def test_connections_from_before_exact_still_work(monkeypatch, tmp_path):
    """Rows saved before Exact Online: no platform column and the plain Yuki key encrypted."""
    import sqlite3

    from cryptography.fernet import Fernet as F

    key = F.generate_key()
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "old.db"))
    monkeypatch.setenv("ACCOUNTING_SECRET", key.decode())
    db = sqlite3.connect(tmp_path / "old.db")
    db.execute("CREATE TABLE connections (email TEXT PRIMARY KEY, key_enc BLOB NOT NULL, region TEXT NOT NULL,"
               " write INTEGER NOT NULL, company TEXT NOT NULL DEFAULT '', updated TEXT NOT NULL)")
    db.execute("INSERT INTO connections VALUES (?, ?, 'be', 1, 'Acme BV', 'x')", ("ann@x.be", F(key).encrypt(b"old-key")))
    db.commit()
    db.close()
    conn = connections.get("ann@x.be")
    assert conn.platform == "yuki" and conn.secret == {"key": "old-key"} and conn.write and conn.company == "Acme BV"


def test_billing_is_off_and_free():
    from app import main
    from fastapi.testclient import TestClient

    c = TestClient(main.app)
    status = c.get("/api/billing").json()
    assert status["enabled"] is False and status["access"] is True
    assert c.post("/api/billing/checkout", json={}).status_code == 404
    assert c.post("/api/billing/webhook", content=b"{}").status_code == 404
