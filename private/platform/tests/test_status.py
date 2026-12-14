import threading
import time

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
    """talivo: development is ahead of main with a backend change; app changed since v1.4.8."""

    def __init__(self):
        self.calls = []

    def get(self, path, ttl=None, raw=False, keep=None):
        value = self._answer(path, raw)
        return keep(value) if keep is not None and value is not None else value

    def _answer(self, path, raw=False):
        self.calls.append(path)
        if path.endswith("/branches/development"):
            if "talivo" not in path:
                return None  # learnfromdata: main alone
            return {"commit": {"sha": MAIN, "commit": {"committer": {"date": "2026-12-11T09:00:00Z"}}}}
        if path.endswith("/branches/main"):
            if "talivo" not in path:
                return {"commit": {"sha": MAIN, "commit": {"committer": {"date": "2026-12-11T09:00:00Z"}}}}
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
                {"name": "Backend", "status": "completed", "conclusion": "cancelled", "head_branch": "development", "head_sha": MAIN, "event": "pull_request"},
                {"name": "Backend", "status": "completed", "conclusion": "failure", "head_branch": "development", "head_sha": MAIN, "event": "workflow_dispatch"},
                {"name": "Backend", "status": "completed", "conclusion": "success", "head_branch": "development", "head_sha": OLD, "event": "push"},
                {"name": "Flutter", "status": "in_progress", "conclusion": None, "head_branch": "development", "head_sha": MAIN, "event": "push"},
                {"name": "Backend", "status": "completed", "conclusion": "success", "head_branch": "development", "head_sha": PROD, "event": "push"},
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
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z", PROD, "main"), None)}]}}},
            {"node": {"id": "s", "name": "staging", "isEphemeral": False, "serviceInstances": {"edges": [
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z", OLD, "development"), None)},
                {"node": _inst(_dep("SUCCESS", "2026-12-10T10:00:00Z"), None, name="Postgres", source={"image": "pg"}, domains={})}]}}},
            {"node": {"id": "pr", "name": "pr-12", "isEphemeral": True, "serviceInstances": {"edges": [
                {"node": _inst(None, None)}]}}},
        ]}}]


def test_collect_status_parts(monkeypatch):
    for k in ("ASC_KEY_ID", "ASC_ISSUER_ID", "ASC_KEY_P8", "PLAY_SERVICE_ACCOUNT_JSON"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(status, "ping", lambda url: {"up": True, "code": 200, "ms": 42})
    monkeypatch.setattr(status, "min_app_version", lambda app: "1.3.0")
    monkeypatch.setattr(status, "APPS", [BY_SLUG["talivo"]])
    gh = FakeGitHub()

    services = status.collect_services(FakeRailway(), gh)
    assert services["errors"] == []
    [talivo] = services["apps"]
    assert talivo["mobile"] is True
    rows = {(s["service"], s["environment"]): s for s in talivo["services"]}
    assert set(rows) == {("api", "production"), ("api", "staging"), ("Postgres", "staging")}  # no PR environment
    prod, stage = rows[("api", "production")], rows[("api", "staging")]
    # production runs the head of its branch; staging's commit is behind main but not in api/
    assert prod["drift"] == {"behind": 0, "changed": False} and prod["sha"] == PROD[:7]
    assert stage["drift"] == {"behind": 3, "changed": False}
    assert prod["health"]["up"] and rows[("Postgres", "staging")]["health"] is None
    assert all("_url" not in s for s in talivo["services"])  # no domains on the public page
    assert prod["railway"].startswith("https://railway.com/project/") and "environmentId=" in prod["railway"]

    [repo] = status.collect_repos(gh)["apps"]
    r = repo["repo"]
    assert r["promote"] == {"ahead": 3, "behind": 0, "backendChanged": True}
    assert r["work"] == "development" and r["main"]["sha"] == PROD and r["development"]["sha"] == MAIN
    # learnfromdata has main alone: work lands there, nothing to promote
    lfd = status.repo_status(gh, BY_SLUG["learnfromdata"])
    assert (lfd["work"], lfd["development"], lfd["promote"]) == ("main", None, None) and lfd["main"]["sha"] == MAIN
    assert [(c["workflow"], c["conclusion"]) for c in r["ci"]] == [("Backend", "failure"), ("Flutter", None)]
    # main's CI: the runs of its own commit
    assert [(c["workflow"], c["conclusion"], c["sha"]) for c in r["mainCi"]] == [("Backend", "success", PROD[:7])]
    assert lfd["mainCi"] == []
    m = r["mobile"]
    assert (m["version"], m["public"], m["beta"]) == ("1.4.9+53", "v1.4.8", "v1.4.9-beta")
    assert m["sinceRelease"]["appChanged"] is True and m["release"]["conclusion"] == "success"

    [stores] = status.collect_stores(gh)["apps"]
    assert stores["stores"] == {"ios": None, "android": None, "package": "ai.learnfromdata.talivo",
                                "iosConfigured": False, "androidConfigured": False, "minAppVersion": "1.3.0"}


def test_collect_status_survives_railway_and_github_failing(monkeypatch):
    class Down:
        def instances(self, ids):
            raise RailwayError("HTTP 500")

    class Limited:
        def get(self, *a, **k):
            raise status.GitHubError("GitHub: rate limited (HTTP 403)")

    monkeypatch.setattr(status, "min_app_version", lambda app: None)
    services = status.collect_services(Down(), Limited())
    assert any("Railway" in e for e in services["errors"]) and all(a["services"] == [] for a in services["apps"])
    repos = status.collect_repos(Limited())
    assert any("rate limited" in e for e in repos["errors"]) and all(a["repo"] is None for a in repos["apps"])
    stores = status.collect_stores(Limited())
    assert all(a["stores"] is None for a in stores["apps"])


def test_status_parts_answer_from_cache_and_refresh_in_the_background(monkeypatch):
    calls = []
    release = threading.Event()

    def fetch():
        calls.append(1)
        if len(calls) > 1:
            release.wait(5)  # a slow provider
        return {"generatedAt": str(len(calls)), "apps": [], "errors": []}

    part = main.Fresh(fetch, ttl=60)
    assert part.get()["generatedAt"] == "1"  # the first one is fetched there and then
    part.at -= 61  # it gets old
    t = time.time()
    assert part.get()["generatedAt"] == "1" and time.time() - t < 1  # still answered at once
    part.get()
    assert len(calls) == 2  # one refresh at a time
    release.set()
    for _ in range(50):
        if part.get()["generatedAt"] == "2":
            break
        time.sleep(0.05)
    assert part.get()["generatedAt"] == "2"


def test_status_endpoint_parts_and_hidden_errors(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setitem(main.STATUS_PARTS, "repos", main.Fresh(
        lambda: {"generatedAt": "x", "apps": [], "errors": ["GitHub: HTTP 500 for repos/secret"]}, 60))
    c = TestClient(main.app)
    assert c.get("/api/status/repos").json()["errors"] == ["some sources could not be read"]
    assert c.get("/api/status/other").status_code == 404
    assert c.post("/api/status/repos").status_code == 405


def test_drift_when_history_was_rewritten_compares_the_folder():
    class Rewritten:
        """main no longer holds the deployed commit; api/ differs, web/ does not."""

        def get(self, path, ttl=None, raw=False, keep=None):
            if "/compare/" in path:
                return None  # no common ancestor
            ref = path.split("ref=")[1]
            if path.startswith("repos/o/r/contents?"):
                return [{"name": "api", "type": "dir", "sha": f"api-{ref[:1]}"},
                        {"name": "web", "type": "dir", "sha": "web-same"}]
            raise AssertionError(path)

    heads = {("o/r", "main"): {"sha": MAIN}}
    row = {"repo": "o/r", "branch": "main", "sha": OLD, "folder": "api"}
    assert status.drift(Rewritten(), row, heads) == {"behind": None, "changed": True, "rewritten": True}
    assert status.drift(Rewritten(), {**row, "folder": "web"}, heads) == {"behind": None, "changed": False, "rewritten": True}


def test_watch_patterns_decide_what_counts_as_behind():
    """A service with Railway watch patterns (the site at the repo root) lags only on files they match."""
    class Compare:
        def __init__(self, files):
            self.files = files

        def get(self, path, ttl=None, raw=False, keep=None):
            assert "/compare/" in path
            return {"ahead_by": 3, "files": [{"filename": f} for f in self.files]}

    heads = {("o/r", "main"): {"sha": MAIN}}
    site = {"repo": "o/r", "branch": "main", "sha": OLD, "folder": None, "watch": ["/website/**", "/artifacts/**"]}
    assert status.drift(Compare(["private/platform/app.py"]), site, heads) == {"behind": 3, "changed": False}
    assert status.drift(Compare(["website/src/x.astro"]), site, heads) == {"behind": 3, "changed": True}
    assert status.drift(Compare(["private/platform/app.py"]), {**site, "watch": []}, heads)["changed"] is True


def test_watch_pattern_matching():
    assert status._watched("api/app/main.py", ["/api/**", "!/api/tests/**"])
    assert not status._watched("api/tests/t.py", ["/api/**", "!/api/tests/**"])
    assert status._watched("docs/a/README.md", ["*.md"])
    assert not status._watched("websites/x", ["/website/**"])
    assert status._watch_dirs(["/website/**", "/artifacts/**"]) == ["website", "artifacts"]
    assert status._watch_dirs(["*.md"]) is None


def test_store_builds_get_their_tag_commit_and_how_far_their_branch_is():
    """Live builds against production (a release ships what production holds), test builds against main."""
    class Tags:
        def get(self, path, ttl=None, raw=False, keep=None):
            if path.endswith("/branches/main") or path.endswith("/branches/development"):
                return {"commit": {"sha": MAIN, "commit": {"committer": {"date": "x"}, "message": "m"}}}
            if "matching-refs/tags/v1.4.8" in path:
                return [{"ref": "refs/tags/v1.4.8", "object": {"sha": "t" * 40, "type": "tag"}},
                        {"ref": "refs/tags/v1.4.8-ios", "object": {"sha": PROD, "type": "commit"}}]
            if "matching-refs/tags/v1.4.9" in path:
                return [{"ref": "refs/tags/v1.4.9-beta", "object": {"sha": OLD, "type": "commit"}}]
            if "/git/tags/" in path:
                return {"object": {"sha": MAIN}}
            if "/compare/" in path:
                return {"ahead_by": 4, "files": [{"filename": "app/lib/x.dart"}]}
            raise AssertionError(path)

    stores = {"ios": {"live": "1.4.8", "latest": {"version": "1.4.9", "state": "IN_REVIEW"}, "build": None},
              "android": {"production": {"name": "1.4.8"}, "internal": {"name": "53 (1.4.9)"}, "old": {"name": "x"}}}
    status.store_commits(Tags(), BY_SLUG["talivo"], stores)
    # iOS prefers its own tag; the annotated v1.4.8 leads to the branch head itself
    assert stores["ios"]["liveCommit"] == {"tag": "v1.4.8-ios", "sha": PROD[:7], "ref": "main", "behind": 4, "changed": True}
    assert stores["ios"]["latest"]["commit"] is None  # no public v1.4.9 tag for the App Store
    assert stores["android"]["production"]["commit"] == {"tag": "v1.4.8", "sha": MAIN[:7], "ref": "main", "behind": 0, "changed": False}
    assert stores["android"]["internal"]["commit"]["tag"] == "v1.4.9-beta"
    assert stores["android"]["internal"]["commit"]["ref"] == "development"
    assert stores["android"]["old"]["commit"] is None


# ---- the GitHub cache keeps only what Status reads (whole answers held the service near 1 GB)


class _Res:
    def __init__(self, body: str):
        self.body = body.encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _big_compare() -> dict:
    return {
        "ahead_by": 2, "behind_by": 1, "status": "diverged",
        "base_commit": {"sha": PROD, "commit": {"committer": {"date": "2026-12-09T09:00:00Z"}, "message": "x" * 5000}},
        "commits": [{"sha": MAIN, "commit": {"message": "m" * 2000}} for _ in range(50)],
        "files": [{"filename": f"api/app/f{i}.py", "patch": "+" * 3000, "status": "modified"} for i in range(100)],
    }


def test_github_cache_keeps_only_what_compare_reads(monkeypatch):
    import json as _json

    big = _big_compare()
    monkeypatch.setattr(status.urllib.request, "urlopen", lambda req, timeout: _Res(_json.dumps(big)))
    monkeypatch.setattr(status.GitHub, "_cache", {})
    gh = status.GitHub()

    c = status.compare(gh, "dezwier/talivo", PROD, MAIN)

    assert c == {
        "ahead_by": 2, "behind_by": 1,
        "files": [{"filename": f"api/app/f{i}.py"} for i in range(100)],
        "base_commit": {"commit": {"committer": {"date": "2026-12-09T09:00:00Z"}}},
    }
    (cached,) = status.GitHub._cache.values()
    assert cached[1] == c
    assert len(_json.dumps(cached[1])) * 50 < len(_json.dumps(big))
    assert status._under(c["files"], "api")


def test_slim_runs_keep_what_status_reads():
    run = {"name": "Backend", "status": "completed", "conclusion": "success", "event": "push",
           "head_branch": "development", "head_sha": MAIN, "created_at": "2026-12-14T19:06:26Z",
           "html_url": "https://github.com/x", "repository": {"big": "x" * 5000}, "actor": {"login": "x"}}
    slim = status._slim_runs({"workflow_runs": [run], "total_count": 1})
    assert slim == {"workflow_runs": [{k: run[k] for k in status._RUN_FIELDS}]}
    assert status._latest_runs(slim) == status._latest_runs({"workflow_runs": [run]})
    assert status._slim_runs({}) == {"workflow_runs": []}
