import base64
import json

import jwt
import pytest
from app import stores
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec


@pytest.fixture(autouse=True)
def fresh_cache():
    stores._cache.clear()


def _p8():
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    return key, pem


def test_release_ids_from_the_workflow():
    wf = "jobs:\n  release:\n    with:\n      directory: app\n      bundle-id: ai.x.talivo\n      package-name: ai.x.talivo_app\n"
    assert stores.release_ids(wf) == ("ai.x.talivo", "ai.x.talivo_app")
    assert stores.release_ids(None) == (None, None)


def test_keys_raw_or_base64(monkeypatch):
    monkeypatch.setenv("PLAY_SERVICE_ACCOUNT_JSON", base64.b64encode(b'{"a": 1}').decode())
    assert stores._secret("PLAY_SERVICE_ACCOUNT_JSON") == '{"a": 1}'
    monkeypatch.setenv("PLAY_SERVICE_ACCOUNT_JSON", '{"a": 1}')
    assert stores._secret("PLAY_SERVICE_ACCOUNT_JSON") == '{"a": 1}'


def test_asc_token_is_a_signed_es256_jwt(monkeypatch):
    key, pem = _p8()
    monkeypatch.setenv("ASC_KEY_ID", "KID123")
    monkeypatch.setenv("ASC_ISSUER_ID", "iss-1")
    monkeypatch.setenv("ASC_KEY_P8", base64.b64encode(pem.encode()).decode())
    token = stores._asc_token()
    assert jwt.get_unverified_header(token)["kid"] == "KID123"
    claims = jwt.decode(token, key.public_key(), algorithms=["ES256"], audience="appstoreconnect-v1")
    assert claims["iss"] == "iss-1" and claims["exp"] - claims["iat"] <= 1200


def test_ios_status(monkeypatch):
    monkeypatch.setattr(stores, "_asc_token", lambda: "t")
    calls = []

    def get(path, params, token):
        calls.append(path)
        if path == "apps":
            return {"data": [{"id": "1", "attributes": {"bundleId": "ai.x"}}]}
        if path.endswith("appStoreVersions"):
            return {"data": [
                {"attributes": {"versionString": "1.4.7", "appStoreState": "READY_FOR_SALE", "createdDate": "2026-12-01"}},
                {"attributes": {"versionString": "1.4.8", "appStoreState": "WAITING_FOR_REVIEW", "createdDate": "2026-12-10"}},
            ]}
        return {"data": [{"attributes": {"version": "52", "processingState": "VALID", "uploadedDate": "2026-12-10"}}],
                "included": [{"type": "preReleaseVersions", "attributes": {"version": "1.4.8"}}]}

    monkeypatch.setattr(stores, "_asc_get", get)
    assert stores.ios_status("ai.x") == {
        "appId": "1",
        "live": "1.4.7",
        "latest": {"version": "1.4.8", "state": "WAITING_FOR_REVIEW"},
        "build": {"version": "1.4.8", "build": "52", "state": "VALID", "at": "2026-12-10"},
    }
    stores.ios_status("ai.x")
    assert len(calls) == 3  # cached


def test_play_tracks_pick_the_release_that_matters():
    tracks = [
        {"track": "internal", "releases": [{"name": "1.4.9", "versionCodes": ["53"], "status": "completed"}]},
        {"track": "production", "releases": [
            {"name": "1.4.7", "versionCodes": ["51"], "status": "completed"},
            {"name": "1.4.8", "versionCodes": ["52"], "status": "inProgress", "userFraction": 0.2}]},
        {"track": "beta", "releases": [{"status": "draft"}]},
    ]
    out = stores.play_tracks(tracks)
    assert list(out) == ["production", "internal"]
    assert out["production"] == {"name": "1.4.8", "codes": ["52"], "status": "inProgress", "fraction": 0.2}


def test_android_status_never_commits_the_edit(monkeypatch):
    done = []

    class Res:
        def __init__(self, code, body):
            self.status_code, self._body, self.ok = code, body, code < 400

        def json(self):
            return self._body

    class Session:
        def post(self, url, json=None, timeout=None):
            done.append(("POST", url))
            return Res(200, {"id": "e1"})

        def get(self, url, timeout=None):
            done.append(("GET", url))
            return Res(200, {"tracks": [{"track": "production", "releases": [{"name": "1.0.7", "versionCodes": ["14"], "status": "completed"}]}]})

        def delete(self, url, timeout=None):
            done.append(("DELETE", url))

    monkeypatch.setattr(stores, "_play_session", lambda: Session())
    assert stores.android_status("ai.x")["production"]["name"] == "1.0.7"
    assert [m for m, _ in done] == ["POST", "GET", "DELETE"]
    assert not any(":commit" in u for _, u in done)


def test_store_status_one_store_failing_leaves_the_other(monkeypatch):
    monkeypatch.setenv("ASC_KEY_ID", "k")
    monkeypatch.setenv("ASC_ISSUER_ID", "i")
    monkeypatch.setenv("ASC_KEY_P8", "p")
    monkeypatch.setenv("PLAY_SERVICE_ACCOUNT_JSON", json.dumps({}))

    def boom(b):
        raise stores.StoreError("HTTP 401")

    monkeypatch.setattr(stores, "ios_status", boom)
    monkeypatch.setattr(stores, "android_status", lambda p: {"production": {"name": "1.0"}})
    out, errors = stores.store_status("bundle-id: a.b\npackage-name: a.b\n")
    assert out["ios"] is None and out["android"] == {"production": {"name": "1.0"}}
    assert errors == ["App Store (a.b): HTTP 401"]


def test_android_retries_an_edit_another_one_dropped(monkeypatch):
    calls = []

    class Res:
        def __init__(self, code, body):
            self.status_code, self._body, self.ok = code, body, code < 400

        def json(self):
            return self._body

    class Session:
        def post(self, url, json=None, timeout=None):
            calls.append("POST")
            return Res(200, {"id": f"e{len(calls)}"})

        def get(self, url, timeout=None):
            if calls.count("POST") == 1:
                return Res(400, {"error": {"message": "This Edit has been deleted."}})
            return Res(200, {"tracks": [{"track": "production", "releases": [{"name": "1.0.7", "versionCodes": ["14"], "status": "completed"}]}]})

        def delete(self, url, timeout=None):
            calls.append("DELETE")

    monkeypatch.setattr(stores, "_play_session", lambda: Session())
    monkeypatch.setattr(stores.time, "sleep", lambda s: None)
    assert stores.android_status("ai.retry")["production"]["name"] == "1.0.7"
    assert calls == ["POST", "DELETE", "POST", "DELETE"]


def test_a_failed_read_serves_the_last_good_one(monkeypatch):
    stores._cache["k"] = (stores.time.time() - stores.STORE_TTL - 5, {"old": True})

    def boom():
        raise stores.StoreError("Google Play: HTTP 400 for tracks")

    assert stores._cached("k", boom) == {"old": True}
    stores._cache["k"] = (stores.time.time() - stores.KEEP_LAST - 5, {"old": True})
    with pytest.raises(stores.StoreError):
        stores._cached("k", boom)
