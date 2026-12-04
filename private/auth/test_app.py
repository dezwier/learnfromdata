import time

import pytest
from fastapi.testclient import TestClient

import app as auth

SECRET = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"
KEY = "test-session-key"
ORIGIN = {"origin": "https://testserver", "host": "testserver"}


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setenv("PRIVATE_PASSWORD_HASH", auth.hash_password("correct horse battery", n=2**10))
    monkeypatch.setenv("PRIVATE_TOTP_SECRET", SECRET)
    monkeypatch.setenv("PRIVATE_SESSION_KEY", KEY)
    auth.codes.last_counter = -1
    auth.limiter.by_ip.clear()
    auth.limiter.all.clear()
    monkeypatch.setattr(auth.time, "sleep", lambda s: None)


@pytest.fixture
def client():
    return TestClient(auth.app, base_url="https://testserver")


def code_now(offset=0):
    return auth.totp(SECRET, int(time.time() // 30) + offset)


def login(client, password="correct horse battery", code=None, next="/private/accounting/"):
    return client.post(
        "/private/login", data={"password": password, "code": code or code_now(), "next": next},
        headers=ORIGIN, follow_redirects=False,
    )


def test_totp_matches_rfc6238_vector():
    # RFC 6238 appendix B, SHA-1, T = 59 s: 94287082 -> last 6 digits
    assert auth.totp(base64_secret(b"12345678901234567890"), 1) == "287082"


def base64_secret(raw):
    import base64

    return base64.b32encode(raw).decode()


def test_password_hash_roundtrip():
    stored = auth.hash_password("pw-123456789", n=2**10)
    assert auth.check_password("pw-123456789", stored)
    assert not auth.check_password("pw-12345678", stored)
    assert not auth.check_password("x", "garbage")


def test_check_is_401_without_session(client):
    assert client.get("/private/_check").status_code == 401


def test_login_sets_session_and_check_passes(client):
    r = login(client)
    assert r.status_code == 303 and r.headers["location"] == "/private/accounting/"
    cookie = r.headers["set-cookie"]
    for flag in ("HttpOnly", "Secure", "SameSite=strict", "Path=/private"):
        assert flag.lower() in cookie.lower()
    assert client.get("/private/_check").status_code == 204
    assert client.get("/private/").status_code == 200


def test_wrong_password_or_code_fails(client):
    assert login(client, password="nope nope nope").status_code == 401
    assert login(client, code="000000" if code_now() != "000000" else "111111").status_code == 401
    assert client.get("/private/_check").status_code == 401


def test_code_cannot_be_reused(client):
    code = code_now()
    assert login(client, code=code).status_code == 303
    client.cookies.clear()
    assert login(client, code=code).status_code == 401


def test_rate_limit_blocks_after_five_failures(client):
    for _ in range(auth.IP_FAILS):
        login(client, password="wrong wrong wrong")
    assert login(client).status_code == 429


def test_next_must_stay_on_this_site(client):
    for bad in ("https://evil.example/", "//evil.example/", "elsewhere", "/private/\\evil", "/private//x", "javascript:x"):
        assert auth.safe_next(bad) == "/private/"
    assert auth.safe_next("/#artifacts") == "/#artifacts"
    assert login(client, next="https://evil.example/").headers["location"] == "/private/"
    assert login(client, next="/#artifacts", code=code_now(1)).headers["location"] == "/#artifacts"


def test_session_lists_apps_only_when_signed_in(client):
    assert client.get("/private/session").json() == {"signedIn": False, "apps": []}
    login(client)
    body = client.get("/private/session").json()
    assert body["signedIn"] and body["apps"][0]["href"] == "/private/accounting/"


def test_logout_returns_to_next(client):
    login(client)
    r = client.post("/private/logout", data={"next": "/"}, headers=ORIGIN, follow_redirects=False)
    assert r.headers["location"] == "/"
    assert client.get("/private/session").json()["signedIn"] is False


def test_cross_origin_post_is_refused(client):
    r = client.post(
        "/private/login", data={"password": "x", "code": "1"},
        headers={"origin": "https://evil.example"}, follow_redirects=False,
    )
    assert r.status_code == 403


def test_expired_or_tampered_session_is_rejected():
    token = auth.make_session(KEY, hours=1, now=1000)
    assert auth.valid_session(KEY, token, now=1000)
    assert not auth.valid_session(KEY, token, now=1000 + 3601)
    assert not auth.valid_session("other-key", token, now=1000)
    assert not auth.valid_session(KEY, token[:-2] + "xx", now=1000)


def test_unconfigured_server_refuses_login(client, monkeypatch):
    monkeypatch.delenv("PRIVATE_TOTP_SECRET")
    assert login(client).status_code == 503


def test_index_redirects_to_login_when_signed_out(client):
    r = client.get("/private/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/private/login"
    assert r.headers["cache-control"] == "no-store"


def test_json_login_for_the_top_bar(client):
    h = {**ORIGIN, "accept": "application/json"}
    r = client.post("/private/login", data={"password": "nope nope nope", "code": "123456"}, headers=h)
    assert r.status_code == 401 and r.json() == {"ok": False, "error": "Wrong password or code."}
    r = client.post("/private/login", data={"password": "correct horse battery", "code": code_now()}, headers=h)
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert client.get("/private/session").json()["signedIn"] is True


def test_thumbs_only_when_signed_in(client, tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    monkeypatch.setattr(auth, "THUMBS", tmp_path)
    assert client.get("/private/thumbs/a.jpg").status_code == 404
    login(client)
    assert client.get("/private/thumbs/a.jpg").content == b"jpg"
    assert client.get("/private/thumbs/..%2Fapp.py").status_code == 404
