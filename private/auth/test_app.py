import time
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import app as auth

KEY = "test-session-key"
CLIENT_ID = "client-123.apps.googleusercontent.com"
ADMIN = "dewaele.desire@gmail.com"
ORIGIN = {"origin": "https://testserver", "host": "testserver"}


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


def sign_in(client, monkeypatch, email=ADMIN, next="/private/accounting/", over=None):
    r = client.get("/private/login", params={"next": next}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith(auth.GOOGLE_AUTH)
    q = parse_qs(urlsplit(r.headers["location"]).query)
    assert q["redirect_uri"] == ["https://learnfromdata.ai/private/auth/google/callback"]
    monkeypatch.setattr(auth, "exchange_code", lambda code: claims(q["nonce"][0], email, over))
    return client.get(auth.CALLBACK, params={"code": "c", "state": q["state"][0]}, follow_redirects=False)


def test_admin_signs_in_and_gets_the_private_apps(client, monkeypatch):
    r = sign_in(client, monkeypatch)
    assert r.status_code == 303 and r.headers["location"] == "/private/accounting/"
    cookie = r.headers["set-cookie"].lower()
    for flag in ("httponly", "secure", "samesite=lax", "path=/private"):
        assert flag in cookie
    assert client.get("/private/_check").status_code == 204
    s = client.get("/private/session").json()
    assert s["signedIn"] and s["admin"] and s["name"] == "Desiré" and s["apps"][0]["href"] == "/private/accounting/"


def test_anyone_can_sign_in_but_sees_no_private_apps(client, monkeypatch):
    sign_in(client, monkeypatch, email="someone@example.com", next="/")
    s = client.get("/private/session").json()
    assert s["signedIn"] and not s["admin"] and s["apps"] == []
    assert client.get("/private/_check").status_code == 403
    assert client.get("/private/").status_code == 403


def test_signed_out(client):
    assert client.get("/private/_check").status_code == 401
    assert client.get("/private/session").json() == {"signedIn": False, "admin": False, "apps": []}
    r = client.get("/private/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/private/login")


@pytest.mark.parametrize("over", [
    {"aud": "someone-else"}, {"iss": "https://evil.example"}, {"email_verified": False},
    {"exp": 1}, {"nonce": "wrong"},
])
def test_bad_id_tokens_are_refused(client, monkeypatch, over):
    assert sign_in(client, monkeypatch, over=over).status_code == 400
    assert client.get("/private/_check").status_code == 401


def test_state_must_match(client, monkeypatch):
    client.get("/private/login", follow_redirects=False)
    monkeypatch.setattr(auth, "exchange_code", lambda code: pytest.fail("must not exchange"))
    assert client.get(auth.CALLBACK, params={"code": "c", "state": "forged"}).status_code == 400


def test_callback_without_login_cookie_is_refused(client):
    assert client.get(auth.CALLBACK, params={"code": "c", "state": "x"}).status_code == 400


def test_next_must_stay_on_this_site():
    for bad in ("https://evil.example/", "//evil.example/", "elsewhere", "/private/\\evil", "/a//b", "javascript:x"):
        assert auth.safe_next(bad) == "/"
    assert auth.safe_next("/#artifacts") == "/#artifacts"


def test_logout(client, monkeypatch):
    sign_in(client, monkeypatch)
    assert client.post("/private/logout", data={"next": "/x"}, headers={"origin": "https://evil.example"}).status_code == 403
    r = client.post("/private/logout", data={"next": "/"}, headers=ORIGIN, follow_redirects=False)
    assert r.headers["location"] == "/"
    assert client.get("/private/session").json()["signedIn"] is False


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
    assert client.get("/private/thumbs/a.jpg").status_code == 404
    sign_in(client, monkeypatch, email="someone@example.com", next="/")
    assert client.get("/private/thumbs/a.jpg").status_code == 404
    client.cookies.clear()
    sign_in(client, monkeypatch)
    assert client.get("/private/thumbs/a.jpg").content == b"jpg"
    assert client.get("/private/thumbs/..%2Fapp.py").status_code == 404


def test_not_configured(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID")
    assert client.get("/private/login").status_code == 503
