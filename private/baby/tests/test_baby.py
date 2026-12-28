import importlib
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ORIGIN = "https://private.learnfromdata.ai"
A, B, C = "a@example.com", "b@example.com", "c@example.com"


def make(tmp_path, monkeypatch, gate="", seed=""):
    monkeypatch.setenv("BABY_DB", str(tmp_path / "baby.db"))
    monkeypatch.setenv("BABY_PHOTOS", str(tmp_path / "photos"))
    monkeypatch.setenv("PRIVATE_GATE_SECRET", gate)
    monkeypatch.setenv("BABY_SEED", seed)
    from app import main, store
    importlib.reload(store)
    importlib.reload(main)
    return TestClient(main.app)


@pytest.fixture
def client(tmp_path, monkeypatch):
    return make(tmp_path, monkeypatch, gate="s3")


def h(email="", origin=ORIGIN, gate="s3"):
    out = {"x-private-gate": gate, "x-user-email": email}
    if origin:
        out["origin"] = origin
    return out


def png(w=3000, h_=2000, exif=False):
    img = Image.new("RGB", (w, h_), (200, 120, 90))
    buf = io.BytesIO()
    if exif:
        e = Image.Exif()
        e[0x010F] = "CameraMaker"
        img.save(buf, "JPEG", exif=e)
    else:
        img.save(buf, "PNG")
    return buf.getvalue()


def journal(client, email=A, **kw):
    r = client.post("/api/journal", json={"due": "2027-04-27", **kw}, headers=h(email))
    assert r.status_code == 200, r.text
    return r.json()


def test_health_needs_no_gate_everything_else_does(client):
    assert client.get("/health").text == "ok"
    assert client.get("/api/me").status_code == 403
    assert client.get("/api/me", headers=h(gate="wrong")).status_code == 403
    assert client.get("/api/me", headers=h()).json() == {"email": "", "journal": None}


def test_signed_out_cannot_write(client):
    assert client.post("/api/journal", json={"due": "2027-04-27"}, headers=h()).status_code == 401
    assert client.post("/api/entries", json={"kind": "note", "day": "2027-01-01", "data": {}}, headers=h()).status_code == 401


def test_writes_only_from_the_private_origin(client):
    r = client.post("/api/journal", json={"due": "2027-04-27"}, headers=h(A, origin="https://learnfromdata.ai"))
    assert r.status_code == 403
    assert client.post("/api/journal", json={"due": "2027-04-27"}, headers=h(A, origin="")).status_code == 403


def test_create_patch_delete_journal(client):
    j = journal(client, name="Bean")
    assert j["due"] == "2027-04-27" and j["birth"] is None and j["name"] == "Bean"
    assert j["members"] == [A] and j["entries"] == []
    assert client.post("/api/journal", json={"due": "2027-05-01"}, headers=h(A)).status_code == 409
    j = client.patch("/api/journal", json={"birth": "2027-04-20", "name": "Ada"}, headers=h(A)).json()
    assert (j["birth"], j["name"], j["due"]) == ("2027-04-20", "Ada", "2027-04-27")
    assert client.patch("/api/journal", json={"birth": None}, headers=h(A)).json()["birth"] is None
    assert client.patch("/api/journal", json={"due": "soon"}, headers=h(A)).status_code == 422
    assert client.delete("/api/journal", headers=h(A)).status_code == 204
    assert client.get("/api/me", headers=h(A)).json()["journal"] is None


def test_partner_shares_the_journal_and_a_stranger_does_not(client, tmp_path):
    journal(client)
    e = client.post("/api/entries", json={"kind": "note", "day": "2027-01-02", "data": {"text": "kick!"}}, headers=h(A)).json()
    assert e["by"] == A and e["kind"] == "note" and e["data"] == {"text": "kick!"}
    j = client.post("/api/journal/members", json={"email": " B@Example.com "}, headers=h(A)).json()
    assert j["members"] == [A, B]
    mine = client.get("/api/me", headers=h(B)).json()["journal"]
    assert [x["id"] for x in mine["entries"]] == [e["id"]]
    # the partner can change it; a stranger cannot see or touch it
    assert client.patch(f"/api/entries/{e['id']}", json={"data": {"text": "two kicks"}}, headers=h(B)).json()["data"]["text"] == "two kicks"
    assert client.get("/api/me", headers=h(C)).json()["journal"] is None
    assert client.patch(f"/api/entries/{e['id']}", json={"data": {}}, headers=h(C)).status_code == 404
    assert client.delete(f"/api/entries/{e['id']}", headers=h(C)).status_code == 404
    assert client.post("/api/journal/members", json={"email": B}, headers=h(C)).status_code == 404
    # someone already in a journal cannot be added to another
    journal(client, C)
    assert client.post("/api/journal/members", json={"email": A}, headers=h(C)).status_code == 409
    assert client.post("/api/journal/members", json={"email": "nope"}, headers=h(C)).status_code == 422


def test_leaving_and_last_member(client):
    journal(client)
    client.post("/api/journal/members", json={"email": B}, headers=h(A))
    j = client.delete(f"/api/journal/members/{A}", headers=h(B)).json()
    assert j["members"] == [B]
    assert client.get("/api/me", headers=h(A)).json()["journal"] is None
    assert client.delete(f"/api/journal/members/{B}", headers=h(B)).status_code == 204
    assert client.get("/api/me", headers=h(B)).json()["journal"] is None


def test_entry_rules(client):
    journal(client)
    def post(body):
        return client.post("/api/entries", json=body, headers=h(A))
    assert post({"kind": "diary", "day": "2027-01-01", "data": {}}).status_code == 422
    assert post({"kind": "note", "day": "01/01/2027", "data": {}}).status_code == 422
    assert post({"kind": "photo", "day": "2027-01-01", "data": {}}).status_code == 422  # photos go through /photos
    assert post({"kind": "note", "day": "2027-01-01", "data": {"text": "x" * 30000}}).status_code == 413
    t = post({"kind": "todo", "day": "2027-02-01", "data": {"text": "buy cot", "done": False}}).json()
    t2 = client.patch(f"/api/entries/{t['id']}", json={"day": "2027-02-03", "data": {"text": "buy cot", "done": True}}, headers=h(A)).json()
    assert t2["day"] == "2027-02-03" and t2["data"]["done"] is True
    assert client.delete(f"/api/entries/{t['id']}", headers=h(A)).status_code == 204
    assert client.delete(f"/api/entries/{t['id']}", headers=h(A)).status_code == 404


def test_a_tick_replaces_the_earlier_tick_for_that_item(client):
    journal(client)
    def post(done):
        return client.post("/api/entries", json={"kind": "tick", "day": "2027-01-01", "data": {"key": "folic", "done": done}}, headers=h(A)).json()
    first, second = post(True), post(False)
    assert first["id"] == second["id"]
    ticks = [e for e in client.get("/api/me", headers=h(A)).json()["journal"]["entries"] if e["kind"] == "tick"]
    assert len(ticks) == 1 and ticks[0]["data"]["done"] is False


def test_photo_is_resized_and_stripped(client, tmp_path):
    journal(client)
    r = client.post("/api/photos", data={"day": "2027-01-05", "caption": "20 weeks"},
                    files={"file": ("a.jpg", png(exif=True), "image/jpeg")}, headers=h(A))
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["kind"] == "photo" and e["data"] == {"caption": "20 weeks", "w": 1600, "h": 1067}
    got = client.get(f"/api/photos/{e['id']}", headers=h(A, origin=""))
    assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
    img = Image.open(io.BytesIO(got.content))
    assert img.size == (1600, 1067) and not dict(img.getexif())
    assert client.get(f"/api/photos/{e['id']}", headers=h(C, origin="")).status_code == 404
    assert client.get(f"/api/photos/{e['id']}", headers=h(origin="")).status_code == 404
    # deleting the entry removes the file; deleting the journal removes the rest
    assert len(list((tmp_path / "photos").rglob("*.jpg"))) == 1
    client.delete(f"/api/entries/{e['id']}", headers=h(A))
    assert not list((tmp_path / "photos").rglob("*.jpg"))
    client.post("/api/photos", data={"day": "2027-01-05"}, files={"file": ("a.png", png(40, 30), "image/png")}, headers=h(A))
    client.delete("/api/journal", headers=h(A))
    assert not list((tmp_path / "photos").rglob("*.jpg"))


def test_bad_uploads_store_nothing(client, tmp_path):
    journal(client)
    def up(body):
        return client.post("/api/photos", data={"day": "2027-01-05"}, files={"file": ("a.jpg", body, "image/jpeg")}, headers=h(A))
    assert up(b"not an image").status_code == 400
    assert up(b"x" * (15 * 1024 * 1024 + 1)).status_code == 413
    assert client.get("/api/me", headers=h(A)).json()["journal"]["entries"] == []
    assert not list((tmp_path / "photos").rglob("*.jpg"))


def test_seed_creates_the_journal_once(tmp_path, monkeypatch):
    seed = json.dumps({"members": [A, "B@example.com"], "due": "2027-04-27", "name": "Bean"})
    c = make(tmp_path, monkeypatch, gate="s3", seed=seed)
    j = c.get("/api/me", headers=h(B)).json()["journal"]
    assert j["members"] == [A, B] and j["due"] == "2027-04-27" and j["name"] == "Bean"
    c.patch("/api/journal", json={"due": "2027-05-01"}, headers=h(A))
    c = make(tmp_path, monkeypatch, gate="s3", seed=seed)  # a restart keeps their changes
    assert c.get("/api/me", headers=h(A)).json()["journal"]["due"] == "2027-05-01"


def test_a_broken_seed_does_not_stop_the_service(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch, seed="{not json")
    assert c.get("/health").text == "ok"


def test_local_mode_without_gate_is_one_user(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    assert c.get("/api/me").json()["email"] == "local"
    assert c.post("/api/journal", json={"due": "2027-04-27"}).status_code == 200


def test_a_journal_has_limits(client, monkeypatch):
    from app import main
    journal(client)
    monkeypatch.setattr(main, "MAX_MEMBERS", 2)
    monkeypatch.setattr(main, "MAX_ENTRIES", 1)
    assert client.post("/api/journal/members", json={"email": B}, headers=h(A)).status_code == 200
    assert client.post("/api/journal/members", json={"email": C}, headers=h(A)).status_code == 409
    note = {"kind": "note", "day": "2027-01-01", "data": {"text": "x"}}
    assert client.post("/api/entries", json=note, headers=h(A)).status_code == 200
    assert client.post("/api/entries", json=note, headers=h(A)).status_code == 409
    r = client.post("/api/photos", data={"day": "2027-01-05"}, files={"file": ("a.png", png(40, 30), "image/png")}, headers=h(A))
    assert r.status_code == 409
