import hashlib
import hmac
import subprocess
from datetime import datetime, timezone

import pytest
from app import code, main
from app.apps import App
from fastapi.testclient import TestClient


def test_categories():
    assert code.categories("app/lib/features/push/push_service.dart") == {
        "part": "App (Flutter)", "language": "Dart", "feature": "Push"}
    assert code.categories("api/tests/test_auth.py") == {"part": "Tests", "language": "Python", "feature": "Sign-in & account"}
    assert code.categories("backend/alembic/versions/0001_init.py")["part"] == "Migrations"
    assert code.categories("flutter/ios/Runner/AppDelegate.swift")["part"] == "Native shells"
    assert code.categories("shared/premium/SPEC.md")["part"] == "Docs"
    assert code.categories("shared/premium/python/lfd_premium/api.py")["part"] == "Shared library (lfd)"
    assert code.categories("backend/app/dinosaurs.py")["feature"] == code.OTHER_FEATURE
    for skipped in ("app/lib/models/user.g.dart", "website/package-lock.json", "app/pubspec.lock",
                    "private/platform/app/static/chart.umd.min.js", "assets/logo.png", "README"):
        assert code.categories(skipped) is None


def test_parse_log_skips_binary_and_other_files():
    text = ("@@aaa 100 First commit\n10\t0\tapp/lib/main.dart\n-\t-\tapp/assets/a.png\n5\t0\tapp/pubspec.lock\n"
            "@@bbb 200 Second: push\n3\t8\tapp/lib/push.dart\n")
    first, second = code.parse_log(text)
    assert (first.sha, first.ts, first.subject, first.added, first.removed) == ("aaa", 100, "First commit", 10, 0)
    assert dict(first.net["language"]) == {"Dart": 10}
    assert dict(second.net["feature"]) == {"Push": -5}


def _repo(tmp_path):
    """A small git repo: a file, a feature folder, then the folder moved to shared code."""
    src = tmp_path / "src"
    src.mkdir()
    def run(*a, **env):
        return subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True,
                              env={"GIT_AUTHOR_DATE": env.get("d", ""), "GIT_COMMITTER_DATE": env.get("d", ""),
                                   "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    run("config", "uploadpack.allowFilter", "true")
    (src / "app" / "lib").mkdir(parents=True)
    (src / "app" / "lib" / "main.dart").write_text("a\nb\nc\n")
    run("add", ".")
    run("commit", "-qm", "Start", d="2026-11-01T12:00:00Z")
    (src / "api").mkdir()
    (src / "api" / "push.py").write_text("x\n" * 10)
    run("add", ".")
    run("commit", "-qm", "Push in the app", d="2026-12-01T12:00:00Z")
    (src / "api" / "push.py").write_text("x\n" * 2)
    run("add", ".")
    run("commit", "-qm", "Push on the shared package", d="2026-12-04T12:00:00Z")
    return src, run


def test_sync_and_summarize(tmp_path, monkeypatch):
    src, run = _repo(tmp_path)
    monkeypatch.setattr(code, "CODE_DIR", tmp_path / "clones")
    monkeypatch.setattr(code, "GIT_URL", f"file://{tmp_path}/{{name}}")
    store = code.CodeStore([App("demo", "Demo", "#000", "me/src")])
    store.sync_all()
    repo = store.repos["demo"]
    assert repo.error is None and len(repo.commits) == 3

    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    d = code.summarize(store, "7d", now)
    (app,) = d["apps"]
    assert app["totals"]["part"] == {"App (Flutter)": 3, "Backend": 2}
    assert app["start"]["part"] == {"App (Flutter)": 3}  # Nov 28: before both push commits
    assert app["totals"]["feature"] == {code.OTHER_FEATURE: 3, "Push": 2}
    assert app["commitsInRange"] == 2 and (app["added"], app["removed"]) == (10, 8)
    assert app["series"]["part"]["Backend"][-1] == 2
    assert len(app["series"]["part"]["Backend"]) == len(d["points"])
    assert [c["subject"] for c in app["biggest"]] == ["Push in the app", "Push on the shared package"]
    # Latest commits: newest first, whatever the range (the first commit is before this one).
    assert [c["subject"] for c in app["latest"]][:2] == ["Push on the shared package", "Push in the app"]
    assert len(app["latest"]) == 3

    # A new commit is read incrementally.
    (src / "api" / "push.py").write_text("")
    run("add", ".")
    run("commit", "-qm", "Drop push", d="2026-12-05T10:00:00Z")
    v = store.version
    store.sync_all()
    assert store.version > v and len(repo.commits) == 4
    assert repo.health is not None and repo.health_head == repo.head
    assert code.summarize(store, "all", now)["apps"][0]["totals"]["part"] == {"App (Flutter)": 3}


def test_api_code_and_webhook(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main.code_store, "start", lambda: None)
    poked = []
    monkeypatch.setattr(main.code_store, "poke", lambda: poked.append(1))
    client = TestClient(main.app)
    r = client.get("/api/code?range=30d")
    assert r.status_code == 200 and {a["slug"] for a in r.json()["apps"]} >= {"talivo", "learnfromdata"}
    assert client.get("/api/code?range=2d").status_code == 400

    body = b'{"ref":"refs/heads/main"}'
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s3cret")
    assert client.post("/api/github/webhook", content=body, headers={"x-github-event": "push"}).status_code == 403
    sig = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    r = client.post("/api/github/webhook", content=body, headers={"x-github-event": "push", "x-hub-signature-256": sig})
    assert r.status_code == 202 and poked == [1]
    # Other routes stay read-only.
    assert client.post("/api/code").status_code == 405


def test_git_never_detaches_its_housekeeping():
    """A detached gc outlives the git that started it; orphans pile up until fork() fails."""
    from app.code import _auth_args

    for token in ("", "secret"):
        args = _auth_args(token)
        assert "gc.autoDetach=false" in args and "maintenance.autoDetach=false" in args
