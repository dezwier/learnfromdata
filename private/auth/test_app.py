import time
from urllib.parse import parse_qs, urlsplit

import app as auth
import pytest
from fastapi.testclient import TestClient

KEY = "test-session-key"
CLIENT_ID = "client-123.apps.googleusercontent.com"
ADMIN = "dewaele.desire@gmail.com"
PRIV = "https://private.learnfromdata.ai"
SITE = "https://learnfromdata.ai"
ORIGIN = {"origin": SITE}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setenv("PRIVATE_SESSION_KEY", KEY)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "secret")
    monkeypatch.setenv("PRIVATE_ADMINS", ADMIN)


@pytest.fixture
def client():
    return TestClient(auth.app, base_url="https://testserver")


def claims(real_nonce, email=ADMIN, over=None):
    return {"iss": "https://accounts.google.com", "aud": CLIENT_ID, "exp": time.time() + 600, "nonce": real_nonce,
            "email": email, "email_verified": True, "given_name": "Desiré", **(over or {})}


def sign_in(client, monkeypatch, email=ADMIN, next="/accounting/", over=None):
    r = client.get("/login", params={"next": next}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith(auth.GOOGLE_AUTH)
    q = parse_qs(urlsplit(r.headers["location"]).query)
    assert q["redirect_uri"] == [PRIV + "/auth/google/callback"]
    monkeypatch.setattr(auth, "exchange_code", lambda code: claims(q["nonce"][0], email, over))
    return client.get(auth.CALLBACK, params={"code": "c", "state": q["state"][0]}, follow_redirects=False)


APP = {"name": "Books", "path": "/accounting/", "topic": "Finance", "blurb": "b",
       "thumb": {"light": "/thumbs/accounting-light.jpg", "dark": "/thumbs/accounting-dark.jpg"}}


def test_admin_signs_in_and_gets_the_private_apps(client, monkeypatch):
    monkeypatch.setattr(auth, "APPS", [APP])
    r = sign_in(client, monkeypatch)
    assert r.status_code == 303 and r.headers["location"] == PRIV + "/accounting/"
    cookie = r.headers["set-cookie"].lower()
    for flag in ("httponly", "secure", "samesite=lax", "path=/;"):
        assert flag in cookie
    check = client.get("/_check")
    assert check.status_code == 204 and check.headers["x-user-email"]
    s = client.get("/session").json()
    assert s["signedIn"] and s["admin"] and s["name"] == "Desiré" and s["apps"][0]["href"] == PRIV + "/accounting/"
    assert s["apps"][0]["thumb"]["dark"] == PRIV + "/thumbs/accounting-dark.jpg"


def test_anyone_can_sign_in_but_sees_no_private_apps(client, monkeypatch):
    sign_in(client, monkeypatch, email="someone@example.com", next="/")
    s = client.get("/session").json()
    assert s["signedIn"] and not s["admin"] and s["apps"] == []
    assert client.get("/_check").status_code == 403
    assert client.get("/denied").status_code == 403


def test_signed_out(client):
    assert client.get("/_check").status_code == 401
    assert client.get("/session").json() == {"signedIn": False, "admin": False, "apps": []}
    r = client.get("/session", headers=ORIGIN)
    assert r.headers["access-control-allow-origin"] == SITE and r.headers["access-control-allow-credentials"] == "true"
    assert "access-control-allow-origin" not in client.get("/session", headers={"origin": "https://evil.example"}).headers


@pytest.mark.parametrize("over", [
    {"aud": "someone-else"}, {"iss": "https://evil.example"}, {"email_verified": False},
    {"exp": 1}, {"nonce": "wrong"},
])
def test_bad_id_tokens_are_refused(client, monkeypatch, over):
    assert sign_in(client, monkeypatch, over=over).status_code == 400
    assert client.get("/_check").status_code == 401


def test_state_must_match(client, monkeypatch):
    client.get("/login", follow_redirects=False)
    monkeypatch.setattr(auth, "exchange_code", lambda code: pytest.fail("must not exchange"))
    assert client.get(auth.CALLBACK, params={"code": "c", "state": "forged"}).status_code == 400


def test_callback_without_login_cookie_is_refused(client):
    assert client.get(auth.CALLBACK, params={"code": "c", "state": "x"}).status_code == 400


def test_next_must_stay_on_this_site():
    for bad in ("https://evil.example/", "//evil.example/", "elsewhere", "/x\\evil", "javascript:x",
                "http://learnfromdata.ai/", "https://learnfromdata.ai.evil.example/", "https://learnfromdata.ai//evil.example",
                "https://user@evil.example/", "/a\nb"):
        assert auth.safe_next(bad) == SITE + "/", bad
    assert auth.safe_next("/accounting/#x") == PRIV + "/accounting/#x"
    assert auth.safe_next(SITE + "/#artifacts") == SITE + "/#artifacts"
    assert auth.safe_next("https://www.learnfromdata.ai/x") == "https://www.learnfromdata.ai/x"


def test_logout(client, monkeypatch):
    sign_in(client, monkeypatch)
    assert client.post("/logout", data={"next": "/x"}, headers={"origin": "https://evil.example"}).status_code == 403
    r = client.post("/logout", data={"next": SITE + "/"}, headers=ORIGIN, follow_redirects=False)
    assert r.headers["location"] == SITE + "/"
    assert client.get("/session").json()["signedIn"] is False


def test_sealed_cookies_expire_and_resist_tampering():
    token = auth.seal(KEY, {"e": ADMIN}, 3600, now=1000)
    assert auth.unseal(KEY, token, now=1000)["e"] == ADMIN
    assert auth.unseal(KEY, token, now=1000 + 3601) is None
    assert auth.unseal("other", token, now=1000) is None
    mac = token.split(".")[1]
    forged = auth.b64(b'{"e":"x@y.z","x":99999999999}')
    assert auth.unseal(KEY, f"{forged}.{mac}", now=1000) is None


def test_thumbs_only_for_admins(client, tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    monkeypatch.setattr(auth, "THUMBS", tmp_path)
    assert client.get("/thumbs/a.jpg").status_code == 404
    sign_in(client, monkeypatch, email="someone@example.com", next="/")
    assert client.get("/thumbs/a.jpg").status_code == 404
    client.cookies.clear()
    sign_in(client, monkeypatch)
    assert client.get("/thumbs/a.jpg").content == b"jpg"
    assert client.get("/thumbs/..%2Fapp.py").status_code == 404


def test_not_configured(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID")
    assert client.get("/login").status_code == 503


def test_who_names_the_signed_in_user_or_nobody(client, monkeypatch):
    r = client.get("/_who")
    assert r.status_code == 204 and r.headers["x-user-email"] == ""
    sign_in(client, monkeypatch, email="Someone@Example.com", next="/")
    r = client.get("/_who")
    assert r.status_code == 204 and r.headers["x-user-email"] == "someone@example.com"


def test_every_private_app_thumb_exists():
    for a in auth.APPS:
        for path in (a.get("thumb") or {}).values():
            assert (auth.THUMBS / path.removeprefix("/thumbs/")).is_file(), path
