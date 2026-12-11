from app import main, status
from app.apps import BY_SLUG
from app.railway import RailwayError
from fastapi.testclient import TestClient

MAIN = "a" * 40
PROD = "b" * 40
OLD = "c" * 40


def test_release_tags_public_and_beta():
    tags = ["v1.4.2", "v1.4.10-ios", "v1.4.11-beta", "v1.4.3-android-beta", "build-7", "v1.4.9"]
    assert status.latest_tags(tags) == {"public": "v1.4.10-ios", "beta": "v1.4.11-beta"}
    assert status.latest_tags([]) == {"public": None, "beta": None}
    assert status.parse_tag("v1.4.2-ios-beta") == ((1, 4, 2), {"ios", "beta"})
    assert status.parse_tag("release") is None


def test_pubspec_version():
    assert status.pubspec_version("name: app\n# v\nversion: 1.4.8+52 # bumped\n") == "1.4.8+52"
    assert status.pubspec_version(None) is None


def _inst(active=None, latest=None, **kw):
    return {"serviceName": kw.get("name", "api"), "rootDirectory": kw.get("root", "/api"), "healthcheckPath": kw.get("hc"),
            "cronSchedule": kw.get("cron"), "source": kw.get("source", {"repo": "dezwier/talivo"}),
            "domains": kw.get("domains", {"serviceDomains": [{"domain": "api.up.railway.app"}], "customDomains": []}),
            "activeDeployments": [active] if active else [], "latestDeployment": latest}


def _dep(status_, at, sha=MAIN, branch="main"):
    return {"status": status_, "createdAt": at, "meta": {"commitHash": sha, "branch": branch}}


def test_service_states():
    env = {"name": "staging"}
    ok = _dep("SUCCESS", "2026-12-10T10:00:00Z")
    assert status.service_row(env, _inst(ok, ok))["state"] == "running"
    # a skipped deploy (watch paths) after it changes nothing
    assert status.service_row(env, _inst(ok, _dep("SKIPPED", "2026-12-11T10:00:00Z")))["state"] == "running"
    assert status.service_row(env, _inst(ok, _dep("BUILDING", "2026-12-11T10:00:00Z")))["state"] == "deploying"
    row = status.service_row(env, _inst(ok, _dep("FAILED", "2026-12-11T10:00:00Z")))
    assert (row["state"], row["pending"]) == ("failed", "FAILED")
    assert status.service_row(env, _inst(_dep("CRASHED", "2026-12-10T10:00:00Z"), None))["state"] == "crashed"
    assert status.service_row(env, _inst(None, None))["state"] == "none"
    row = status.service_row(env, _inst(ok, ok, hc="/health"))
    assert row["_url"] == "https://api.up.railway.app/health" and row["folder"] == "api"
    assert status.service_row(env, _inst(ok, ok, cron="0 * * * *"))["_url"] is None
    pg = status.service_row(env, _inst(ok, ok, source={"image": "postgres"}, domains={}))
    assert pg["image"] and pg["_url"] is None


class FakeGitHub:
    """talivo: main is ahead of production with a backend change; app changed since v1.4.8."""

    def __init__(self):
        self.calls = []

    def get(self, path, ttl=None, raw=False):
        self.calls.append(path)
        if path.endswith("/branches/main"):
            return {"commit": {"sha": MAIN, "commit": {"committer": {"date": "2026-12-11T09:00:00Z"}}}}
        if path.endswith("/branches/production"):
            if "talivo" not in path:
                return None
            return {"commit": {"sha": PROD, "commit": {"committer": {"date": "2026-12-10T09:00:00Z"}}}}
        if "/compare/" in path:
            base = path.split("/compare/")[1].split("...")[0]
            files = [{"filename": "api/app/main.py"}] if base == PROD else [{"filename": "app/lib/main.dart"}]
            if base == OLD:
                files = [{"filename": "docs/readme.md"}]
            return {"ahead_by": 3, "behind_by": 0, "files": files,
                    "base_commit": {"commit": {"committer": {"date": "2026-12-09T09:00:00Z"}}}}
        if "/actions/runs?" in path:
            return {"workflow_runs": [
                {"name": "Backend", "status": "completed", "conclusion": "failure", "head_branch": "main", "head_sha": MAIN},
                {"name": "Backend", "status": "completed", "conclusion": "success", "head_branch": "main", "head_sha": OLD},
                {"name": "Flutter", "status": "in_progress", "conclusion": None, "head_branch": "main", "head_sha": MAIN},
            ]}
        if "release.yml/runs" in path:
            return {"workflow_runs": [{"name": "Release", "status": "completed", "conclusion": "success", "head_branch": "v1.4.8"}]}
        if "release.yml" in path and "contents" in path:
            return "    with:\n      bundle-id: ai.learnfromdata.talivo\n      package-name: ai.learnfromdata.talivo\n"
        if "pubspec.yaml" in path:
            return "version: 1.4.9+53\n"
        if "matching-refs/tags" in path:
            return [{"ref": "refs/tags/v1.4.8"}, {"ref": "refs/tags/v1.4.9-beta"}]
        raise AssertionError(path)


class FakeRailway:
    def instances(self, ids):
        talivo = BY_SLUG["talivo"].project_id
        return [{"id": talivo, "name": "talivo", "environments": {"edges": [
            {"node": {"id": "p", "name": "production", "isEphemeral": False, "serviceInstances": {"edges": [
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z", PROD, "production"), None)}]}}},
            {"node": {"id": "s", "name": "staging", "isEphemeral": False, "serviceInstances": {"edges": [
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z", OLD, "main"), None)},
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z"), None, name="Postgres", source={"image": "pg"}, domains={})}]}}},
            {"node": {"id": "pr", "name": "pr-12", "isEphemeral": True, "serviceInstances": {"edges": [
                {"node": _inst(None, None)}]}}},
        ]}}]


def test_collect_status(monkeypatch):
    for k in ("ASC_KEY_ID", "ASC_ISSUER_ID", "ASC_KEY_P8", "PLAY_SERVICE_ACCOUNT_JSON"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(status, "ping", lambda url: {"up": True, "code": 200, "ms": 42})
    monkeypatch.setattr(status, "min_app_version", lambda app: "1.3.0")
    monkeypatch.setattr(status, "APPS", [BY_SLUG["talivo"]])
    out = status.collect_status(FakeRailway(), FakeGitHub())
    assert out["errors"] == []
    [talivo] = out["apps"]
    rows = {(s["service"], s["environment"]): s for s in talivo["services"]}
    assert set(rows) == {("api", "production"), ("api", "staging"), ("Postgres", "staging")}  # no PR environment
    prod, stage = rows[("api", "production")], rows[("api", "staging")]
    # production runs the head of its branch; staging's commit is behind main but not in api/
    assert prod["drift"] == {"behind": 0, "changed": False} and prod["sha"] == PROD[:7]
    assert stage["drift"] == {"behind": 3, "changed": False}
    assert prod["health"]["up"] and rows[("Postgres", "staging")]["health"] is None
    assert all("_url" not in s for s in talivo["services"])  # no domains on the public page
    r = talivo["repo"]
    assert r["promote"] == {"ahead": 3, "behind": 0, "backendChanged": True}
    assert [(c["workflow"], c["conclusion"]) for c in r["ci"]] == [("Backend", "failure"), ("Flutter", None)]
    m = r["mobile"]
    assert (m["version"], m["public"], m["beta"], m["minAppVersion"]) == ("1.4.9+53", "v1.4.8", "v1.4.9-beta", "1.3.0")
    assert m["sinceRelease"]["appChanged"] is True and m["release"]["conclusion"] == "success"
    assert m["stores"] == {"ios": None, "android": None, "iosConfigured": False, "androidConfigured": False}


def test_collect_status_survives_railway_and_github_failing(monkeypatch):
    class Down:
        def instances(self, ids):
            raise RailwayError("HTTP 500")

    class Limited:
        def get(self, *a, **k):
            raise status.GitHubError("GitHub: rate limited (HTTP 403)")

    monkeypatch.setattr(status, "min_app_version", lambda app: None)
    out = status.collect_status(Down(), Limited())
    assert any("Railway" in e for e in out["errors"]) and any("rate limited" in e for e in out["errors"])
    assert all(a["repo"] is None and a["services"] == [] for a in out["apps"])


def test_status_endpoint_is_cached_and_hides_errors(monkeypatch):
    calls = []

    def fake(r, g):
        calls.append(1)
        return {"generatedAt": "x", "apps": [], "errors": ["GitHub: HTTP 500 for repos/secret"]}

    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main, "collect_status", fake)
    main._status_cache.clear()
    c = TestClient(main.app)
    body = c.get("/api/status").json()
    assert body["errors"] == ["some sources could not be read"]
    c.get("/api/status")
    assert len(calls) == 1  # within the retry window: from the cache
    assert c.post("/api/status").status_code == 405
