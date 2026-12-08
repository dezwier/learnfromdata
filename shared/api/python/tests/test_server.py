import asyncio
import logging

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from lfd_api.client_key import ClientKey
from lfd_api.database import Database, normalize_url
from lfd_api.errors import (
    AppError,
    ConflictError,
    NotFoundError,
    ValidationError,
    add_error_handlers,
)
from lfd_api.ops import hint_figure, ops_figures, pool_pressure, pool_snapshot
from lfd_api.requests import JsonFormatter, RequestLog, RequestMetrics, current_request_id
from lfd_api.server import add_health_routes, is_development
from lfd_api.testing import reset_database, test_database_url
from pydantic import BaseModel
from sqlalchemy import Column, Integer, MetaData, Table, inspect


def test_database_sqlite_session_init_and_ready(tmp_path):
    metadata = MetaData()
    Table("thing", metadata, Column("id", Integer, primary_key=True))
    db = Database(f"sqlite:///{tmp_path}/app.db", metadata=metadata)
    db.init_db()
    assert inspect(db.engine).has_table("thing")
    sessions = db.get_session()
    session = next(sessions)
    assert session.bind is db.engine
    sessions.close()
    assert asyncio.run(db.check_connection()) == (True, "")
    db.ping()
    assert normalize_url("postgres://u@h/db") == "postgresql://u@h/db"


def test_database_not_ready_says_why(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/app.db")
    db.is_sqlite = False  # as a Postgres that does not answer

    def refused():
        raise ConnectionError("connection refused")

    db.ping = refused
    assert asyncio.run(db.check_connection()) == (False, "connection refused")


def test_safe_close_invalidates_a_session_whose_close_fails(tmp_path):
    from sqlalchemy.exc import OperationalError

    db = Database(f"sqlite:///{tmp_path}/app.db", safe_close=True)
    sessions = db.get_session()
    session = next(sessions)
    calls = []

    def broken_close():
        raise OperationalError("ROLLBACK", {}, Exception("SSL EOF"))

    session.close = broken_close
    session.invalidate = lambda: calls.append("invalidated")
    sessions.close()  # runs the finally block: must not raise
    assert calls == ["invalidated"]


def make_app(**options):
    app = FastAPI()
    add_error_handlers(app, **options)

    class Body(BaseModel):
        n: int

    @app.post("/body")
    def body(item: Body):
        return item

    @app.get("/missing")
    def missing():
        raise NotFoundError("Topic not found")

    @app.get("/invalid")
    def invalid():
        raise ValidationError("Bad goal")

    @app.get("/conflict")
    def conflict():
        raise ConflictError("Taken")

    @app.get("/base")
    def base():
        raise AppError("Odd")

    @app.get("/boom")
    def boom():
        raise RuntimeError("kaboom")

    @app.get("/http")
    def http():
        raise HTTPException(status_code=418, detail="teapot")

    return TestClient(app, raise_server_exceptions=False)


def test_app_errors_answer_their_status_and_type():
    client = make_app()
    assert client.get("/missing").status_code == 404
    assert client.get("/missing").json() == {"detail": "Topic not found", "type": "NotFoundError"}
    assert client.get("/invalid").json() == {"detail": "Bad goal", "type": "ValidationError"}
    assert client.get("/conflict").status_code == 409
    assert client.get("/base").status_code == 500
    assert client.get("/http").json() == {"detail": "teapot"}


def test_validation_errors_and_echoed_body():
    plain = make_app().post("/body", json={"n": "x"})
    assert plain.status_code == 422 and set(plain.json()) == {"detail"}
    echoed = make_app(echo_validation_body=True).post("/body", json={"n": "x"})
    assert echoed.status_code == 422 and echoed.json()["body"] == '{"n":"x"}'


def test_unexpected_errors_are_reported_and_hidden_outside_development():
    reported = []
    client = make_app(internal_detail="Try again later.", report=reported.append)
    response = client.get("/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Try again later.", "type": "InternalServerError"}
    assert [str(e) for e in reported] == ["kaboom"]
    dev = make_app(development=True).get("/boom").json()
    assert dev["detail"] == "kaboom" and dev["type"] == "RuntimeError" and "traceback" in dev


def test_database_errors_answer_503_when_asked():
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    app = FastAPI()
    add_error_handlers(app, database_errors=True)

    @app.get("/pool")
    def pool():
        raise PoolTimeout("full")

    @app.get("/dropped")
    def dropped():
        raise OperationalError("SELECT 1", {}, Exception("SSL SYSCALL error"))

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/pool").status_code == 503
    assert client.get("/pool").json()["type"] == "DatabasePoolTimeout"
    body = client.get("/dropped").json()
    assert body["type"] == "DatabaseOperationalError" and "SSL SYSCALL error" in body["detail"]


def test_health_routes():
    async def ready():
        return True, ""

    async def down():
        return False, "database timeout"

    app = FastAPI()
    add_health_routes(app, "Demo API", check_connection=ready, health=lambda: {"json_n": 3})
    client = TestClient(app)
    assert client.get("/").json()["message"] == "Demo API"
    assert client.get("/health").json() == {"status": "healthy", "json_n": 3}
    assert client.get("/ready").json() == {"status": "ready"}
    assert app.openapi()["paths"]["/health"]["get"]["operationId"] == "health_health_get"
    other = FastAPI()
    add_health_routes(other, "Demo API", check_connection=down)
    response = TestClient(other).get("/ready")
    assert response.status_code == 503 and response.json() == {"detail": "database timeout"}
    assert is_development("Dev") and not is_development(None)


def make_logged(metrics, tagged):
    app = FastAPI()
    seen = {}

    @app.get("/{path:path}")
    def anything(path: str):
        seen["id"] = current_request_id()
        return {"ok": path}

    app.add_middleware(RequestLog, metrics=metrics, tag=lambda k, v: tagged.append((k, v)))
    return TestClient(app), seen


def test_request_log_ids_counts_and_hot_paths(caplog):
    metrics = RequestMetrics(["/api/hot"])
    tagged = []
    client, seen = make_logged(metrics, tagged)
    response = client.get("/api/x", headers={"X-Request-ID": "abc"})
    assert response.headers["X-Request-ID"] == "abc" and seen["id"] == "abc"
    assert tagged == [("request_id", "abc")]
    minted = client.get("/api/x").headers["X-Request-ID"]
    assert len(minted) == 32
    client.get("/assets/a.png")
    client.get("/health")
    assert metrics.snapshot() == {"json_n": 2, "assets_n": 1}
    with caplog.at_level(logging.INFO, logger="lfd_api.requests"):
        client.get("/api/hot/word")
    assert any("http request path=/api/hot/word" in r.getMessage() for r in caplog.records)
    stats = metrics.hot_path_snapshot()["/api/hot"]
    assert stats["n"] == 1 and stats["p95_ms"] is not None
    metrics.reset()
    assert metrics.snapshot() == {"json_n": 0, "assets_n": 0}
    assert current_request_id() is None


def test_json_log_lines():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("you",), None)
    assert '"message": "hello you"' in JsonFormatter().format(record)


def make_keyed(**options):
    app = FastAPI()

    @app.get("/{path:path}")
    def anything(path: str):
        return {"ok": path}

    app.add_middleware(ClientKey, **options)
    return TestClient(app)


def test_client_key():
    client = make_keyed(secret="s3cret", exempt_prefixes=["/assets"], query_key_paths=[r"^/audio/\d+$"])
    refused = client.get("/api/x")
    assert refused.status_code == 403
    assert refused.json() == {"detail": "Forbidden", "type": "InvalidOrMissingApiKey"}
    assert client.get("/api/x", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/assets/a.png").status_code == 200
    assert client.get("/audio/12?api_key=s3cret").status_code == 200
    assert client.get("/api/x?api_key=s3cret").status_code == 403
    assert client.options("/api/x").status_code != 403
    assert make_keyed(secret=lambda: "").get("/api/x").status_code == 200
    assert make_keyed(secret="s", development=lambda: True).get("/api/x").status_code == 200


def test_ops_figures(tmp_path):
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{tmp_path}/ops.db")
    pool = pool_snapshot(engine)
    assert set(pool) == {"size", "checkedout", "overflow", "checkedin", "process_limit"}
    metrics = RequestMetrics(["/hot"])
    metrics.record("json")
    metrics.record_hot_path("/hot/x", 12)
    figures = ops_figures(engine, metrics=metrics, connection_budget=90)
    labels = [f["label"] for f in figures]
    assert labels[:3] == ["Database connections", "Postgres max connections", "Requests since start"]
    assert figures[1]["value"] == "?" and figures[1]["hint"] == "all services together may use 90"
    assert {"label": "/hot (p95)", "value": "12 ms", "hint": "1 requests, slowest 12 ms"} in figures
    assert pool_pressure({"checkedout": 9, "process_limit": 10})["code"] == "pool_pressure"
    assert pool_pressure({"checkedout": 1, "process_limit": 10}) is None
    assert hint_figure({"code": "a_b", "severity": "info", "message": "m"}) == {"label": "Info", "value": "a b", "hint": "m"}


def test_test_database_url(monkeypatch, tmp_path):
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    (tmp_path / "demo_test.db").write_text("old")
    assert test_database_url("demo") == f"sqlite:///{tmp_path}/demo_test.db"
    assert not (tmp_path / "demo_test.db").exists()
    monkeypatch.setenv("TEST_DATABASE_URL", "postgres://ci/test")
    assert test_database_url("demo") == "postgresql://ci/test"


def test_reset_database(tmp_path):
    from sqlalchemy import create_engine, text

    metadata = MetaData()
    Table("thing", metadata, Column("id", Integer, primary_key=True))
    engine = create_engine(f"sqlite:///{tmp_path}/r.db")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO thing (id) VALUES (1)"))
    reset_database(engine, metadata)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM thing")).scalar() == 0


@pytest.mark.parametrize("secret", ["", "set"])
def test_load_env(monkeypatch, tmp_path, secret):
    from lfd_api.migrations import load_env

    monkeypatch.setenv("SECRET_KEY", secret)
    monkeypatch.setenv("ENVIRONMENT", "production")
    load_env(tmp_path / "missing.env")
    assert (secret == "") == (__import__("os").environ["ENVIRONMENT"] == "development")
