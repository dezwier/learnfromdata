"""Who sees what: visitors the demo, the owner their apps, other users the repos they add."""
import pytest
from app import code, main, repos
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ORIGIN = {"origin": "https://private.learnfromdata.ai"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "gate")
    monkeypatch.setattr(main, "OWNERS", {"owner@x.com"})
    monkeypatch.setenv("CODE_DB", str(tmp_path / "code.db"))
    monkeypatch.setenv("CODE_SECRET", Fernet.generate_key().decode())
    monkeypatch.setattr(code, "CODE_DIR", tmp_path / "clones")
    monkeypatch.setattr(code.CodeStore, "start", lambda self: None)  # no git in these tests
    main._users.clear()
    main._cache.clear()
    seen = {}

    def github(name, token):
        seen["token"] = token
        if name == "ann/secret":
            if token != "ghp_ann":
                raise repos.RepoError("GitHub has no repo by that name that this token can read")
            return {"github": "ann/secret", "private": True}
        return {"github": name, "private": False}

    monkeypatch.setattr(repos, "check_on_github", github)
    c = TestClient(main.app)
    c.seen = seen
    return c


def h(email=""):
    return {"x-private-gate": "gate", "x-user-email": email}


def test_parse():
    assert repos.parse("dezwier/talivo") == "dezwier/talivo"
    assert repos.parse("https://github.com/dezwier/talivo.git") == "dezwier/talivo"
    assert repos.parse("github.com/a-b/c.d_e/") == "a-b/c.d_e"
    for bad in ("", "talivo", "https://gitlab.com/a/b", "a/b/c", "a/.."):
        with pytest.raises(repos.RepoError):
            repos.parse(bad)


def test_gate_and_origin(client):
    assert client.get("/api/me", headers={"x-user-email": "ann@x.com"}).status_code == 403
    assert client.post("/api/repos", json={"repo": "ann/pub"}, headers=h("ann@x.com")).status_code == 403
    assert client.post("/api/repos", json={"repo": "ann/pub"},
                       headers={**h("ann@x.com"), "origin": "https://evil.example"}).status_code == 403


def test_visitor_and_owner_see_the_studio(client):
    me = client.get("/api/me", headers=h()).json()
    assert (me["signedIn"], me["mode"], me["canAddRepos"]) == (False, "demo", False)
    assert [a["slug"] for a in client.get("/api/code", headers=h()).json()["apps"]][:2] == ["learnfromdata", "talivo"]
    owner = client.get("/api/me", headers=h("owner@x.com")).json()
    assert (owner["mode"], owner["canAddRepos"]) == ("owner", True)


def test_owner_adds_repos_after_the_studio_apps(client):
    own = {**h("owner@x.com"), **ORIGIN}
    assert client.post("/api/repos", json={"repo": "someone/lib"}, headers=own).status_code == 200
    me = client.get("/api/me", headers=h("owner@x.com")).json()
    assert me["mode"] == "owner" and [r["github"] for r in me["repos"]] == ["someone/lib"]
    apps = client.get("/api/code", headers=h("owner@x.com")).json()["apps"]
    assert [a["slug"] for a in apps][:5] == ["learnfromdata", "talivo", "mesozoica", "encyclopia", "cycletravels"]
    assert apps[-1]["github"] == "someone/lib"
    assert len(client.get("/api/health", headers=h("owner@x.com")).json()["apps"]) == 6
    # Visitors still see only the studio's apps.
    assert len(client.get("/api/code", headers=h()).json()["apps"]) == 5
    rid = me["repos"][0]["id"]
    assert client.delete(f"/api/repos/{rid}", headers=own).json()["ok"]
    assert len(client.get("/api/code", headers=h("owner@x.com")).json()["apps"]) == 5


def test_user_adds_public_and_private_repos(client):
    ann = h("ann@x.com")
    assert client.get("/api/me", headers=ann).json()["mode"] == "demo"  # nothing added yet
    assert client.post("/api/repos", json={"repo": "ann/pub", "token": "ghp_ann"}, headers={**ann, **ORIGIN}).json()["private"] is False
    bad = client.post("/api/repos", json={"repo": "ann/secret"}, headers={**ann, **ORIGIN})
    assert bad.status_code == 400 and "token" in bad.json()["detail"]
    ok = client.post("/api/repos", json={"repo": "https://github.com/ann/secret", "token": "ghp_ann"}, headers={**ann, **ORIGIN})
    assert ok.json()["private"] is True
    me = client.get("/api/me", headers=ann).json()
    assert me["mode"] == "connected"
    assert [r["github"] for r in me["repos"]] == ["ann/pub", "ann/secret"]
    assert "ghp_ann" not in str(me)
    apps = client.get("/api/code", headers=ann).json()["apps"]
    assert [a["github"] for a in apps] == ["ann/pub", "ann/secret"]
    # The public repo keeps no token; the private one only the user's own, never the studio's.
    stored = {r.github: r.token for r in repos.list_for("ann@x.com")}
    assert stored == {"ann/pub": "", "ann/secret": "ghp_ann"}
    store = main.user_store("ann@x.com", repos.list_for("ann@x.com"))
    assert {r.github: r.auth_token() for r in store.repos.values()} == stored
    assert all("users/" in str(r.path) for r in store.repos.values())


def test_users_never_see_each_others_repos(client):
    client.post("/api/repos", json={"repo": "ann/pub"}, headers={**h("ann@x.com"), **ORIGIN})
    bo = client.get("/api/me", headers=h("bo@x.com")).json()
    assert (bo["mode"], bo["repos"]) == ("demo", [])
    assert client.get("/api/code", headers=h("bo@x.com")).json()["apps"][0]["slug"] == "learnfromdata"
    rid = client.get("/api/me", headers=h("ann@x.com")).json()["repos"][0]["id"]
    assert client.delete(f"/api/repos/{rid}", headers={**h("bo@x.com"), **ORIGIN}).status_code == 404


def test_remove_goes_back_to_demo(client):
    ann = {**h("ann@x.com"), **ORIGIN}
    rid = client.post("/api/repos", json={"repo": "ann/pub"}, headers=ann).json()["id"]
    assert client.delete(f"/api/repos/{rid}", headers=ann).json()["ok"]
    assert client.get("/api/me", headers=h("ann@x.com")).json()["mode"] == "demo"


def test_limit(client, monkeypatch):
    monkeypatch.setattr(repos, "MAX_REPOS", 2)
    ann = {**h("ann@x.com"), **ORIGIN}
    for n in ("a", "b"):
        assert client.post("/api/repos", json={"repo": f"ann/{n}"}, headers=ann).status_code == 200
    assert client.post("/api/repos", json={"repo": "ann/c"}, headers=ann).status_code == 400
    assert client.post("/api/repos", json={"repo": "ann/a"}, headers=ann).status_code == 200  # same repo again


def test_billing_is_off(client):
    assert client.get("/api/billing", headers=h("ann@x.com")).json() == {
        "enabled": False, "access": True, "subscription": None, "prices": [], "canManage": False}
    assert client.post("/api/billing/checkout", json={}, headers={**h("ann@x.com"), **ORIGIN}).status_code == 404


def test_stripe_webhook_skips_the_origin_check(client):
    # No Origin (it comes from Stripe): not refused by the gate, but 404 while billing is off.
    assert client.post("/api/billing/webhook", content=b"{}", headers=h()).status_code == 404


def test_connections_with_links_and_status(client):
    code.store.repos["talivo"].head, code.store.repos["talivo"].updated = "abc", 1_700_000_000
    code.store.repos["mesozoica"].error = "remote helper 'https' aborted session"
    try:
        client.post("/api/repos", json={"repo": "owner/side"}, headers={**h("owner@x.com"), **ORIGIN})
        conns = {c["slug"]: c for c in client.get("/api/me", headers=h("owner@x.com")).json()["connections"]}
        assert conns["talivo"]["url"] == "https://github.com/dezwier/talivo"
        assert (conns["talivo"]["kind"], conns["talivo"]["status"], conns["talivo"]["connected"]) == ("studio", "ok", True)
        assert conns["mesozoica"]["status"] == "error" and "aborted" in conns["mesozoica"]["detail"]
        side = next(c for c in conns.values() if c["kind"] == "yours")
        assert side["github"] == "owner/side" and side["url"] == "https://github.com/owner/side"
        # Others see only their own repos, never the studio's connections.
        client.post("/api/repos", json={"repo": "ann/pub"}, headers={**h("ann@x.com"), **ORIGIN})
        ann = client.get("/api/me", headers=h("ann@x.com")).json()["connections"]
        assert [c["github"] for c in ann] == ["ann/pub"]
    finally:
        code.store.repos["talivo"].head = None
        code.store.repos["mesozoica"].error = None


def test_owner_disconnects_and_reconnects_a_studio_app(client):
    owner = {**h("owner@x.com"), **ORIGIN}
    assert client.post("/api/studio/talivo", json={"on": False}, headers={**h("ann@x.com"), **ORIGIN}).status_code == 403
    assert client.post("/api/studio/nope", json={"on": False}, headers=owner).status_code == 404
    assert client.post("/api/studio/talivo", json={"on": False}, headers=owner).status_code == 200
    conns = {c["slug"]: c for c in client.get("/api/me", headers=h("owner@x.com")).json()["connections"]}
    assert (conns["talivo"]["connected"], conns["talivo"]["status"]) == (False, "off")
    assert "talivo" not in [a["slug"] for a in client.get("/api/code", headers=h()).json()["apps"]]
    assert "talivo" not in [r.slug for r in code.store.connected()]  # not read either
    client.post("/api/studio/talivo", json={"on": True}, headers=owner)
    assert "talivo" in [a["slug"] for a in client.get("/api/code", headers=h()).json()["apps"]]
