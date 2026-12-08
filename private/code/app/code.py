"""Lines of code per app over time, from each app's git history.

Each repo is kept as a bare partial clone (blobs over 256 kB left on GitHub: images, not code) in
CODE_DIR. One pass of `git log --numstat` along the default branch's first parents gives every
commit's lines added and removed per file; summed from the first commit, that is the size of the
code at every point in time, with no database. New commits are read incrementally: on a GitHub push
webhook (POST /api/github/webhook) and, as a fallback, every POLL_SECONDS.

Every file counts toward one category in each split:
- part: the app (Flutter), backend, admin web, website, shared library, tests, docs, ...
- language: Dart, Python, TypeScript/JavaScript, ...
- feature: sign-in, push, premium, AI, media, ... from words in the path (rest: app-specific)
Lines are physical lines, blank lines included, as git counts them. Lockfiles, generated and
vendored files are left out.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .apps import APPS
from .health import analyze

log = logging.getLogger("platform.code")

CODE_DIR = Path(os.getenv("CODE_DIR", "/tmp/lfd-code"))
POLL_SECONDS = int(os.getenv("CODE_POLL_SECONDS", "300"))
# Users' own repos have no webhook: read them again this often while someone looks at them, and
# stop after IDLE_SECONDS without a visit (the next visit starts again).
USER_POLL_SECONDS = int(os.getenv("CODE_USER_POLL_SECONDS", "900"))
IDLE_SECONDS = int(os.getenv("CODE_IDLE_SECONDS", str(6 * 3600)))
GIT_URL = os.getenv("CODE_GIT_URL", "https://github.com/{repo}.git")  # tests and local runs: file:// clones
SPLITS = ("part", "language", "feature")
CODE_RANGES = {"7d": 7, "30d": 30, "90d": 90, "1y": 365, "all": None}

LANGUAGES = {
    ".dart": "Dart", ".py": "Python",
    ".ts": "TypeScript/JS", ".tsx": "TypeScript/JS", ".js": "TypeScript/JS", ".jsx": "TypeScript/JS",
    ".mjs": "TypeScript/JS", ".cjs": "TypeScript/JS",
    ".astro": "Web (HTML/CSS)", ".html": "Web (HTML/CSS)", ".css": "Web (HTML/CSS)", ".scss": "Web (HTML/CSS)",
    ".swift": "Native (Swift/Kotlin)", ".kt": "Native (Swift/Kotlin)", ".kts": "Native (Swift/Kotlin)",
    ".m": "Native (Swift/Kotlin)", ".java": "Native (Swift/Kotlin)",
    ".sql": "SQL", ".sh": "Shell", ".md": "Markdown",
}
PATHSPEC = [f"*{ext}" for ext in LANGUAGES]
SKIP = re.compile(
    r"(\.g\.dart$|\.freezed\.dart$|\.mocks\.dart$|generated|(^|/)build/|node_modules/|(^|/)Pods/|\.min\.(js|css)$"
    r"|(^|/)vendor/|chart\.umd|(^|/)dist/|\.lock$|lock\.json$)"
)
TEST = re.compile(r"(^|/)(tests?|integration_test|__tests__)/|(^|/)test_[^/]+\.py$|_test\.(dart|py)$|\.(test|spec)\.[jt]sx?$")

# First folder of the path -> part of the app.
PARTS = {
    "app": "App (Flutter)", "flutter": "App (Flutter)", "frontend": "App (Flutter)", "mobile": "App (Flutter)",
    "api": "Backend", "backend": "Backend", "server": "Backend",
    "admin-web": "Admin web",
    "shared": "Shared library (lfd)",
    "website": "Website",
    "private": "Private apps",
    "artifacts": "Artifacts",
}
NATIVE_DIRS = re.compile(r"^[^/]+/(ios|android|macos|windows|linux|web)/")
MIGRATIONS = re.compile(r"(^|/)(alembic|migrations)/")

# Words in the path -> feature; first match wins, so the more specific ones come first.
FEATURES = [
    ("Moderation", r"moderation|report"),
    ("App update", r"app_update|force_update|min_app_version"),
    ("Crash reporting", r"(^|[/_-])errors?([/_.-]|$)|sentry|crash"),
    ("Push", r"push|notification|fcm|apns"),
    ("Premium", r"premium|subscription|purchase|paywall|revenuecat|entitlement"),
    ("Sign-in & account", r"(^|[/_-])auth|account|login|sign_?in|signup|firebase|session|password|profile"),
    ("AI (LLM)", r"llm|openai|gemini|imagen|prompt|(^|[/_-])ai([/_.-]|$)|enrich|rag/"),
    ("Media", r"media|upload|storage|(^|[/_-])r2([/_.-]|$)|photo|image"),
    ("Background jobs", r"(^|[/_-])jobs?([/_.-]|$)|cron|worker|schedul|queue"),
    ("Settings & theme", r"settings|theme|preferences|l10n|i18n|locale|localization"),
    ("Admin", r"admin"),
    ("Accounting", r"accounting|yuki|exact"),
    ("Usage & platform", r"(^|/)platform/|usage"),
    ("Release & CI", r"(^|/)(\.github|release|scripts|tool|ci)/|makefile|dockerfile"),
]
FEATURES_RE = [(name, re.compile(rx)) for name, rx in FEATURES]
OTHER_FEATURE = "App-specific"


def language_of(path: str) -> str | None:
    if SKIP.search(path):
        return None
    dot = path.rfind(".")
    return LANGUAGES.get(path[dot:].lower()) if dot >= 0 else None


def part_of(path: str) -> str:
    if path.endswith(".md"):
        return "Docs"
    if TEST.search(path):
        return "Tests"
    if MIGRATIONS.search(path):
        return "Migrations"
    top = path.split("/", 1)[0] if "/" in path else ""
    part = PARTS.get(top)
    if part == "App (Flutter)" and NATIVE_DIRS.match(path):
        return "Native shells"
    return part or "Other"


def feature_of(path: str) -> str:
    p = path.lower()
    for name, rx in FEATURES_RE:
        if rx.search(p):
            return name
    return OTHER_FEATURE


def categories(path: str) -> dict[str, str] | None:
    lang = language_of(path)
    if lang is None:
        return None
    return {"part": part_of(path), "language": lang, "feature": feature_of(path)}


@dataclass
class Commit:
    sha: str
    ts: int
    subject: str
    added: int = 0
    removed: int = 0
    # split -> category -> net lines
    net: dict[str, dict[str, int]] = field(default_factory=lambda: {s: defaultdict(int) for s in SPLITS})


@dataclass
class Repo:
    slug: str
    name: str
    color: str
    github: str  # owner/name
    commits: list[Commit] = field(default_factory=list)
    head: str | None = None
    branch: str = "main"
    error: str | None = None
    updated: float = 0.0
    health: dict | None = None  # app/health.py at `health_head`
    health_head: str | None = None
    token: str | None = None  # a user's own token ("" for a public repo); None: the studio's GITHUB_TOKEN
    folder: str = ""  # under CODE_DIR: "" for the studio's apps, users/<scope> for a user's repos
    private: bool = False

    @property
    def path(self) -> Path:
        return CODE_DIR / self.folder / f"{self.slug}.git" if self.folder else CODE_DIR / f"{self.slug}.git"

    def auth_token(self) -> str:
        """Never the studio's token for a user's repo: that could read the studio's private repos."""
        return os.getenv("GITHUB_TOKEN", "").strip() if self.token is None else self.token


# Git's housekeeping after a fetch (gc, maintenance) runs in the foreground: detached, it would
# outlive the git that started it and leave orphaned processes behind.
_GIT_CONFIG = ["-c", "gc.autoDetach=false", "-c", "maintenance.autoDetach=false"]


def _auth_args(token: str) -> list[str]:
    if not token:
        return list(_GIT_CONFIG)
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return [*_GIT_CONFIG, "-c", f"http.https://github.com/.extraheader=Authorization: Basic {basic}"]


def _git(repo: Repo | None, *args: str, timeout: int = 600, git_dir: bool = True) -> str:
    cmd = ["git", *_auth_args(repo.auth_token() if repo is not None else "")]
    if repo is not None and git_dir:
        cmd += ["--git-dir", str(repo.path)]
    res = subprocess.run(cmd + list(args), capture_output=True, text=True, errors="replace", timeout=timeout,
                         env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if res.returncode != 0:
        # Never echo the command: it can hold the token.
        raise RuntimeError((res.stderr.strip().splitlines() or ["git failed"])[-1][:300])
    return res.stdout


def _git_bytes(repo: Repo, *args: str, input: bytes | None = None, timeout: int = 600) -> bytes:
    res = subprocess.run(["git", *_auth_args(repo.auth_token()), "--git-dir", str(repo.path), *args], input=input, capture_output=True,
                         timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if res.returncode != 0:
        raise RuntimeError((res.stderr.decode("utf-8", "replace").strip().splitlines() or ["git failed"])[-1][:300])
    return res.stdout


def parse_log(text: str) -> list[Commit]:
    """`git log --numstat --format=@@%H %ct %s` -> commits, oldest last as git prints them."""
    out: list[Commit] = []
    cur: Commit | None = None
    for line in text.split("\n"):
        if line.startswith("@@"):
            sha, ts, *subject = line[2:].split(" ", 2)
            cur = Commit(sha, int(ts), subject[0] if subject else "")
            out.append(cur)
        elif line and cur is not None:
            parts = line.split("\t", 2)
            if len(parts) != 3 or parts[0] == "-":
                continue  # binary
            cats = categories(parts[2])
            if cats is None:
                continue
            a, d = int(parts[0]), int(parts[1])
            cur.added += a
            cur.removed += d
            for split, cat in cats.items():
                cur.net[split][cat] += a - d
    return out


class CodeStore:
    """A set of repos, cloned and read in a background thread; the API reads snapshots.

    The studio's apps (the demo, and the owner's own view) are one store that never stops; each
    signed-in user with repos of their own gets a store of theirs (`repos` given), polled while
    they visit.
    """

    def __init__(self, apps=APPS, repos: list[Repo] | None = None, poll: int = POLL_SECONDS, idle: int | None = None,
                 shown_with: "CodeStore | None" = None, off: Callable[[], set[str]] | None = None):
        self.repos = ({r.slug: r for r in repos} if repos is not None
                      else {a.slug: Repo(a.slug, a.name, a.color, a.github) for a in apps if a.github})
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self._version = 0
        # The owner's own repos are shown after the studio's apps: those stay synced by their own store.
        self.shown_with = shown_with
        self.started = False
        self.stopped = False
        self.poll = poll
        self.idle = idle  # None: never stops
        self.seen = time.time()
        self.off = off or set  # slugs of repos disconnected for now: neither read nor shown

    @property
    def version(self) -> int:
        return self._version + (self.shown_with.version if self.shown_with else 0)

    def shown(self) -> list[Repo]:
        """The repos on the page: the studio's apps first when shown with them, then this store's own."""
        return (self.shown_with.shown() if self.shown_with else []) + self.connected()

    def connected(self) -> list[Repo]:
        off = self.off()
        return [r for r in self.repos.values() if r.slug not in off]

    def changed(self) -> None:
        """Something about the repos shown changed (one connected or disconnected)."""
        with self.lock:
            self._version += 1
        self.poke()

    def start(self) -> None:
        if self.shown_with:
            self.shown_with.start()
        with self.lock:
            self.seen = time.time()
            if self.started or self.stopped:
                return
            self.started = True
        threading.Thread(target=self._loop, name="code-sync", daemon=True).start()

    def stop(self) -> None:
        self.stopped = True
        self.wake.set()

    def poke(self) -> None:
        self.wake.set()

    def _loop(self) -> None:
        while not self.stopped:
            self.sync_all()
            self.wake.wait(self.poll)
            self.wake.clear()
            if self.idle is not None and time.time() - self.seen > self.idle:
                with self.lock:
                    self.started = False  # the next visit starts it again
                return

    def sync_all(self) -> None:
        for repo in self.connected():
            if self.stopped:
                return
            try:
                self.sync(repo)
                repo.error = None
            except Exception as e:  # noqa: BLE001 - one repo failing must not stop the others
                log.warning("code sync %s failed: %s", repo.slug, e)
                repo.error = str(e)

    def sync(self, repo: Repo) -> None:
        repo.path.parent.mkdir(parents=True, exist_ok=True)
        url = GIT_URL.format(repo=repo.github, name=repo.github.split("/")[-1])
        if not (repo.path / "HEAD").exists():
            _git(repo, "clone", "--quiet", "--bare", "--filter=blob:limit=256k", url, str(repo.path), timeout=1200,
                 git_dir=False)
            repo.branch = _git(repo, "symbolic-ref", "--short", "HEAD").strip() or "main"
        else:
            _git(repo, "fetch", "--quiet", "--filter=blob:limit=256k", "origin",
                 f"+refs/heads/{repo.branch}:refs/heads/{repo.branch}", timeout=600)
        head = _git(repo, "rev-parse", repo.branch).strip()
        if head == repo.head:
            repo.updated = time.time()
            self.check_health(repo)
            return
        known = repo.head
        # Incremental when the old head is still on the first-parent line; else read it all again.
        rev = head
        if known:
            try:
                _git(repo, "merge-base", "--is-ancestor", known, head, timeout=60)
                rev = f"{known}..{head}"
            except RuntimeError:  # force-pushed: the old head is gone from the branch
                known = None
        text = _git(repo, "log", "--first-parent", "--diff-merges=first-parent", "--no-renames",
                    "--numstat", "--format=@@%H %ct %s", rev, "--", *PATHSPEC, timeout=1200)
        new = parse_log(text)
        new.reverse()  # oldest first
        with self.lock:
            repo.commits = (repo.commits if known else []) + new
            repo.head = head
            repo.updated = time.time()
            self._version += 1
        self.check_health(repo)

    def check_health(self, repo: Repo) -> None:
        """Dead code, duplication and longest files at the head, once per head (app/health.py)."""
        if repo.head is None or repo.health_head == repo.head:
            return
        head = repo.head
        try:
            health = analyze(lambda *a, input=None: _git_bytes(repo, *a, input=input), categories, head)
        except Exception as e:  # noqa: BLE001 - health is extra; the line counts stand without it
            log.warning("code health %s failed: %s", repo.slug, e)
            health = None
        with self.lock:
            repo.health, repo.health_head = health, head
            self._version += 1


def _ranges_start(days: int | None, first_ts: int, now: datetime) -> datetime:
    if days is None:
        return datetime.fromtimestamp(first_ts, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return (now - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)


def summarize(store: CodeStore, range_: str, now: datetime | None = None) -> dict:
    """Totals, a time series per category and the biggest commits, per repo, for one range."""
    now = now or datetime.now(timezone.utc)
    days = CODE_RANGES[range_]
    with store.lock:
        repos = [(r, list(r.commits)) for r in store.shown()]
    firsts = [cs[0].ts for _, cs in repos if cs]
    start = _ranges_start(days, min(firsts) if firsts else int(now.timestamp()), now)
    span = (now - start).days + 1
    step = 1 if span <= 120 else 7 if span <= 800 else 30  # days per point
    points = []
    t = start
    while t <= now:
        points.append(int(t.timestamp()))
        t += timedelta(days=step)
    end_ts = int(now.timestamp())
    if points[-1] != end_ts:
        points.append(end_ts)
    start_ts = int(start.timestamp())

    out = []
    for repo, commits in repos:
        totals = {s: defaultdict(int) for s in SPLITS}
        before = {s: defaultdict(int) for s in SPLITS}  # at the start of the range
        series = {s: defaultdict(list) for s in SPLITS}
        churn = [[p, 0, 0] for p in points]  # lines added and removed per point's interval
        in_range = []
        i = 0
        for k, p in enumerate(points):
            while i < len(commits) and commits[i].ts <= p:
                c = commits[i]
                for s in SPLITS:
                    for cat, n in c.net[s].items():
                        totals[s][cat] += n
                if c.ts > start_ts:
                    in_range.append(c)
                    churn[k][1] += c.added
                    churn[k][2] += c.removed
                i += 1
            if k == 0:
                for s in SPLITS:
                    before[s] = dict(totals[s])
            for s in SPLITS:
                for cat in set(totals[s]) | set(series[s]):
                    series[s][cat].append(totals[s].get(cat, 0))
        # Categories that came in later: pad their series with zeros at the start.
        for s in SPLITS:
            for cat, vals in series[s].items():
                if len(vals) < len(points):
                    series[s][cat] = [0] * (len(points) - len(vals)) + vals
        biggest = sorted(in_range, key=lambda c: abs(c.added - c.removed), reverse=True)[:50]
        out.append({
            "slug": repo.slug,
            "name": repo.name,
            "color": repo.color,
            "github": repo.github,
            "private": repo.private,
            "branch": repo.branch,
            "ready": repo.head is not None,
            "error": "could not be read" if repo.error else None,
            "head": repo.head,
            "lastCommit": ({"sha": commits[-1].sha, "ts": commits[-1].ts, "subject": commits[-1].subject} if commits else None),
            "commitsTotal": len(commits),
            "commitsInRange": len(in_range),
            "added": sum(c.added for c in in_range),
            "removed": sum(c.removed for c in in_range),
            "totals": {s: {k: v for k, v in totals[s].items() if v} for s in SPLITS},
            "start": {s: {k: v for k, v in before[s].items() if v} for s in SPLITS},
            "series": {s: {k: v for k, v in series[s].items() if any(v)} for s in SPLITS},
            "churn": churn,
            "biggest": [{"sha": c.sha, "ts": c.ts, "subject": c.subject, "added": c.added, "removed": c.removed} for c in biggest],
            # The newest commits whatever the range: what happened lately.
            "latest": [{"sha": c.sha, "ts": c.ts, "subject": c.subject, "added": c.added, "removed": c.removed}
                       for c in reversed(commits[-50:])],
        })
    return {
        "range": range_,
        "points": points,
        "stepDays": step,
        "generatedAt": now.isoformat(),
        "apps": out,
    }


def health_view(store: CodeStore) -> dict:
    with store.lock:
        repos = store.shown()
        return {"apps": [{
            "slug": r.slug, "name": r.name, "color": r.color, "github": r.github, "branch": r.branch,
            "head": r.health_head, "ready": r.health is not None, "health": r.health,
        } for r in repos]}


store = CodeStore()
