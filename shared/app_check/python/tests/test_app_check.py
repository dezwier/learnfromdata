import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_app_check import AppCheck


def verify(token: str) -> dict:
    if token != "good":
        raise ValueError("bad token")
    return {"exp": 10**12}


def make(enforce_now: bool, clock=None, **kw):
    app = FastAPI()

    @app.get("/api/ai/generate")
    def generate():
        return {"ok": True}

    @app.get("/api/feed")
    def feed():
        return {"ok": True}

    @app.post("/webhooks/store")
    def hook():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"ok": True}

    extra = {"clock": clock} if clock else {}
    app.add_middleware(AppCheck, enforce=["/api/ai"], exempt=["/webhooks"], enforce_now=enforce_now,
                       verify=verify, **extra, **kw)
    client = TestClient(app)
    client.get("/health")  # builds the middleware stack
    middleware = app.middleware_stack
    while not isinstance(middleware, AppCheck):
        middleware = middleware.app
    return client, middleware


def test_report_mode_lets_everything_through_and_counts():
    client, mw = make(False)
    assert client.get("/api/ai/generate").status_code == 200
    assert client.get("/api/ai/generate", headers={"X-Firebase-AppCheck": "forged"}).status_code == 200
    assert client.get("/api/feed", headers={"X-Firebase-AppCheck": "good"}).status_code == 200
    assert (mw.stats.missing, mw.stats.invalid, mw.stats.valid, mw.stats.rejected) == (1, 1, 1, 0)


def test_enforce_rejects_only_enforced_paths():
    client, mw = make(True)
    r = client.get("/api/ai/generate")
    assert r.status_code == 403 and r.json()["code"] == "app_check_failed"
    assert client.get("/api/ai/generate", headers={"X-Firebase-AppCheck": "forged"}).status_code == 403
    assert client.get("/api/ai/generate", headers={"X-Firebase-AppCheck": "good"}).status_code == 200
    assert client.get("/api/feed").status_code == 200
    assert mw.stats.rejected == 2


def test_exempt_and_health_are_not_counted():
    client, mw = make(True)
    assert client.post("/webhooks/store").status_code == 200
    assert client.get("/health").status_code == 200
    assert mw.stats.total == 0


def test_a_valid_token_is_verified_once():
    calls = []

    def counting(token):
        calls.append(token)
        return verify(token)

    app = FastAPI()

    @app.get("/api/ai/x")
    def x():
        return {}

    app.add_middleware(AppCheck, enforce=["/api/ai"], enforce_now=True, verify=counting)
    client = TestClient(app)
    for _ in range(3):
        assert client.get("/api/ai/x", headers={"X-Firebase-AppCheck": "good"}).status_code == 200
    assert calls == ["good"]


def test_hourly_summary(caplog, monkeypatch):
    # the logger prints its own lines (propagate off); let caplog see them too
    monkeypatch.setattr(logging.getLogger("lfd_app_check"), "propagate", True)
    now = [1000.0]
    client, mw = make(False, clock=lambda: now[0])
    client.get("/api/feed", headers={"X-Firebase-AppCheck": "good"})
    now[0] += 3601
    with caplog.at_level(logging.INFO, logger="lfd_app_check"):
        client.get("/api/feed")
    assert "1 valid, 1 missing, 0 invalid (50% valid)" in caplog.text
    assert mw.stats.total == 0


def test_env_switch(monkeypatch):
    monkeypatch.setenv("APP_CHECK_ENFORCE", "1")
    client, _ = make(None)
    assert client.get("/api/ai/generate").status_code == 403
    monkeypatch.setenv("APP_CHECK_ENFORCE", "")
    client, _ = make(None)
    assert client.get("/api/ai/generate").status_code == 200


def test_rules_can_name_methods():
    app = FastAPI()

    @app.get("/api/nodes/1")
    def read():
        return {}

    @app.post("/api/nodes/1")
    def write():
        return {}

    @app.get("/api/catalog")
    def catalog():
        return {}

    app.add_middleware(AppCheck, enforce=["POST,PUT /api/nodes"], exempt=["GET /api/catalog"],
                       enforce_now=True, verify=verify)
    client = TestClient(app)
    assert client.get("/api/nodes/1").status_code == 200
    assert client.post("/api/nodes/1").status_code == 403
    assert client.post("/api/nodes/1", headers={"X-Firebase-AppCheck": "good"}).status_code == 200
    assert client.get("/api/catalog").status_code == 200
    middleware = app.middleware_stack
    while not isinstance(middleware, AppCheck):
        middleware = middleware.app
    assert middleware.stats.total == 3  # the catalogue read is not counted


def test_star_is_one_segment():
    app = FastAPI()

    @app.post("/api/activities/{aid}/media")
    def media(aid: int):
        return {}

    @app.post("/api/activities/{aid}/like")
    def like(aid: int):
        return {}

    app.add_middleware(AppCheck, enforce=["POST /api/activities/*/media"], enforce_now=True, verify=verify)
    client = TestClient(app)
    assert client.post("/api/activities/7/media").status_code == 403
    assert client.post("/api/activities/7/like").status_code == 200


def test_the_summary_is_printed_without_the_app_configuring_logging():
    import logging

    from lfd_app_check import middleware

    assert middleware.logger.handlers
    assert middleware.logger.isEnabledFor(logging.INFO)


def test_firebase_started_elsewhere_meanwhile_still_verifies(monkeypatch):
    # lfd-account (sign-in) can start the default app between our check and our initialize_app
    import firebase_admin
    from firebase_admin import app_check
    from lfd_app_check import middleware

    monkeypatch.setattr(firebase_admin, "_apps", {})

    def lost_the_race(*a, **k):
        firebase_admin._apps["[DEFAULT]"] = "their app"
        raise ValueError("The default Firebase app already exists.")

    monkeypatch.setattr(firebase_admin, "initialize_app", lost_the_race)
    monkeypatch.setattr(app_check, "verify_token", lambda token: {"exp": 10**12, "token": token})
    assert middleware._firebase_verify("t") == {"exp": 10**12, "token": "t"}
