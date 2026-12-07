from fastapi import FastAPI
from fastapi.testclient import TestClient

from lfd_api import RateLimit, Rule


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(clock, **options):
    app = FastAPI()

    @app.get("/{path:path}")
    def anything(path: str):
        return {"ok": path}

    @app.post("/{path:path}")
    def post_anything(path: str):
        return {"ok": path}

    app.add_middleware(RateLimit, clock=clock, **options)
    return TestClient(app)


def test_limits_per_rule_and_answers_a_429_with_retry_after():
    clock = Clock()
    client = make(clock, rules=[Rule("/feedback", 2)], default=Rule("", 100))
    assert client.post("/feedback").headers["X-RateLimit-Remaining"] == "1"
    clock.now += 10
    assert client.post("/feedback").status_code == 200
    blocked = client.post("/feedback")
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": blocked.json()["detail"], "code": "rate_limited", "retry_after": 50}
    assert blocked.headers["Retry-After"] == "50"
    # other paths count on their own: browsing does not use up the feedback allowance
    assert client.get("/words").status_code == 200
    clock.now += 50
    assert client.post("/feedback").status_code == 200


def test_clients_are_users_when_known_else_ips():
    clock = Clock()
    client = make(clock, default=Rule("", 1), key=lambda r: r.headers.get("x-user"))
    assert client.get("/a", headers={"x-user": "7"}).status_code == 200
    assert client.get("/a", headers={"x-user": "7"}).status_code == 429
    assert client.get("/a", headers={"x-user": "8"}).status_code == 200
    assert client.get("/a", headers={"X-Real-IP": "1.1.1.1"}).status_code == 200
    assert client.get("/a", headers={"X-Real-IP": "2.2.2.2"}).status_code == 200
    assert client.get("/a", headers={"X-Real-IP": "1.1.1.1"}).status_code == 429


def test_exempt_unlimited_rules_and_health_are_never_counted():
    clock = Clock()
    client = make(clock, rules=[Rule("/quota", None)], default=Rule("", 1),
                  exempt=lambda r: r.query_params.get("cached") == "true")
    for _ in range(3):
        assert client.get("/health").status_code == 200
        assert client.get("/quota").status_code == 200
        assert client.get("/x?cached=true").status_code == 200
    assert client.get("/x").status_code == 200
    assert client.get("/x").status_code == 429


def test_a_failing_key_function_falls_back_to_the_ip():
    def broken(request):
        raise ValueError("bad token")

    client = make(Clock(), default=Rule("", 1), key=broken)
    assert client.get("/a").status_code == 200
    assert client.get("/a").status_code == 429


def test_quiet_clients_are_forgotten():
    clock = Clock()
    client = make(clock, default=Rule("", 5))
    client.get("/a", headers={"X-Real-IP": "1.1.1.1"})
    limiter = client.app.middleware_stack
    while not isinstance(limiter, RateLimit):
        limiter = limiter.app
    clock.now += 4000
    client.get("/a", headers={"X-Real-IP": "2.2.2.2"})
    assert [bucket[1] for bucket in limiter._windows._hits] == ["ip:2.2.2.2"]


def test_reset_all_forgets_counts():
    client = make(Clock(), default=Rule("", 1))
    assert client.get("/a").status_code == 200
    assert client.get("/a").status_code == 429
    RateLimit.reset_all()
    assert client.get("/a").status_code == 200


def test_bearer_user_reads_the_apps_own_token():
    from lfd_api import bearer_user

    tokens = {"good": {"sub": 7}, "uuid": "a-b"}

    def decode(token):
        if token not in tokens:
            raise ValueError("invalid")
        return tokens[token]

    client = make(Clock(), default=Rule("", 1), key=bearer_user(decode))
    assert client.get("/a", headers={"Authorization": "Bearer good"}).status_code == 200
    assert client.get("/a", headers={"Authorization": "Bearer good"}).status_code == 429
    assert client.get("/a", headers={"Authorization": "Bearer uuid"}).status_code == 200
    assert client.get("/a", headers={"Authorization": "Bearer forged"}).status_code == 200  # by IP
    assert client.get("/a").status_code == 429  # the same IP
