"""Status (the Status view): what runs where, and is it up. In three parts, each fetched and
cached on its own so the page can show each as it comes (main.py: STATUS_PARTS): services
(Railway and health), repos (GitHub) and stores (App Store, Google Play).

For each app:
- Backend: every Railway service in every environment (not PR environments), with the commit its
  active deployment runs, a deploy in progress or a failed one, whether its branch has moved on
  with changes in the service's folder since, and whether its domain answers (a request to its
  health check path, else "/"; anything below 500 counts as up).
- Branches: an app repo's work lands on `development`, which Railway's staging environment
  deploys; `main` is what is live, which production deploys (shared/deploy). A repo with no
  `development` (learnfromdata) has `main` alone, live and worked on.
- Promote: what `development` has that `main` lacks.
- Mobile app: the version in pubspec.yaml on development, the latest public and beta release tags,
  the last run of the Release workflow, commits on development since the public release that touch
  the app's folder, and the oldest version the API lets in (`GET {api}/api/v1/config/app-version`).
- Stores (app/stores.py): what the App Store and Google Play have, with the release keys.
- CI: the latest run of each workflow on the branch work lands on.

GitHub is read with GITHUB_TOKEN when set (a fine-grained token with no permissions is enough:
the repos are public); without one GitHub allows 60 requests an hour, too few for every app.
Branch heads and runs are cached for a few minutes, comparisons between two commits for good.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .apps import APPS, PROJECTS, App
from .railway import Railway, RailwayError
from .stores import store_status

GITHUB = "https://api.github.com"
GITHUB_TTL = 180
CI_EVENTS = ("push", "workflow_dispatch")
IN_FLIGHT = {"QUEUED", "WAITING", "INITIALIZING", "BUILDING", "DEPLOYING", "NEEDS_APPROVAL"}
BROKEN = {"FAILED", "CRASHED"}
IGNORED = {"SKIPPED", "REMOVED", "REMOVING"}  # a skipped deploy (watch paths) changes nothing
PING_TIMEOUT = 8
DEV, LIVE = "development", "main"  # an app repo's branches: work lands on DEV, LIVE is live


class GitHubError(Exception):
    pass


class GitHub:
    """Read-only GET client for GitHub's REST API, with a cache: `ttl` seconds, or for good (None)."""

    def __init__(self, token: str = "", timeout: float = 15):
        self.token = token
        self.timeout = timeout

    _cache: dict[str, tuple[float, object]] = {}
    _lock = threading.Lock()

    def get(self, path: str, ttl: float | None = GITHUB_TTL, raw: bool = False, keep=None):
        """The JSON (or text, raw=True) at path; None for a 404 or 422 (no such branch or commit).

        ``keep`` picks what of the answer to cache and return: GitHub's answers carry far more than
        Status reads (a comparison lists every commit and every file's diff, about 100 KB), and a
        cache of 2,000 whole answers held the service at most of a gigabyte."""
        key = f"{raw}:{path}"
        with self._lock:
            hit = self._cache.get(key)
            if hit and (ttl is None or time.time() - hit[0] < ttl):
                return hit[1]
        headers = {
            "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
            "User-Agent": "learnfromdata-platform",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(f"{GITHUB}/{path}", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                body = res.read().decode()
                value = body if raw else json.loads(body)
            if keep is not None and value is not None:
                value = keep(value)
        except urllib.error.HTTPError as e:
            if e.code in (404, 422):
                value = None
            elif e.code in (403, 429):
                raise GitHubError(f"GitHub: rate limited (HTTP {e.code})" + ("" if self.token else "; set GITHUB_TOKEN")) from e
            else:
                raise GitHubError(f"GitHub: HTTP {e.code} for {path}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise GitHubError(f"GitHub unreachable: {e}") from e
        with self._lock:
            if len(self._cache) > 2000:
                self._cache.clear()
            self._cache[key] = (time.time(), value)
        return value


def github() -> GitHub:
    return GitHub(os.getenv("GITHUB_TOKEN", "").strip())


# ---- versions

_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-(.+))?$")


def parse_tag(name: str) -> tuple[tuple[int, int, int], set[str]] | None:
    """v1.4.2-ios-beta -> ((1, 4, 2), {"ios", "beta"}); None for a tag that is no release."""
    m = _TAG.match(name)
    if not m:
        return None
    return (int(m[1]), int(m[2]), int(m[3])), set((m[4] or "").split("-")) - {""}


def latest_tags(names: list[str]) -> dict[str, str | None]:
    """The newest public release tag and the newest beta tag."""
    public, beta = [], []
    for name in names:
        parsed = parse_tag(name)
        if parsed:
            (beta if "beta" in parsed[1] else public).append((parsed[0], name))
    return {"public": max(public)[1] if public else None, "beta": max(beta)[1] if beta else None}


def pubspec_version(text: str | None) -> str | None:
    m = re.search(r"^version:\s*([^\s#]+)", text or "", re.M)
    return m[1] if m else None


def _under(files: list[dict], folder: str | None, watch: list[str] | None = None) -> bool:
    """Any of the changed files that would redeploy the service: one its watch patterns match (Railway's,
    from the repo root), else one in its folder (no folder: the whole repo)."""
    if watch:
        return any(_watched(f["filename"], watch) for f in files)
    folder = (folder or "").strip("/")
    return any(not folder or f["filename"].startswith(folder + "/") for f in files)


def _watched(path: str, patterns: list[str]) -> bool:
    """A gitignore-style match of a repo path against watch patterns ("/website/**", "*.md", "!x")."""
    hit = False
    for raw in patterns:
        neg = raw.startswith("!")
        pat = raw[1:] if neg else raw
        pat = pat.strip()
        rx = re.escape(pat.lstrip("/")).replace(r"\*\*/", "(?:.*/)?").replace(r"\*\*", ".*").replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
        if not pat.startswith("/") and "/" not in pat.rstrip("/"):
            rx = f"(?:.*/)?{rx}"  # a bare name matches at any depth
        if re.fullmatch(rx + "(?:/.*)?", path):
            hit = not neg
    return hit


def _watch_dirs(patterns: list[str]) -> list[str] | None:
    """The folders a set of watch patterns covers (their part before a wildcard); None: not just folders."""
    out = []
    for p in patterns:
        if p.startswith("!"):
            continue
        head = re.split(r"[*?\[]", p.lstrip("/"), maxsplit=1)[0].rstrip("/")
        if not head or head != p.lstrip("/").split("/*")[0].rstrip("/"):
            return None
        out.append(head)
    return out or None


def _slim_compare(c: dict) -> dict:
    """What Status reads of a comparison: the counts, the changed paths, the base commit's date."""
    date = ((c.get("base_commit") or {}).get("commit") or {}).get("committer", {}).get("date")
    return {
        "ahead_by": c.get("ahead_by"), "behind_by": c.get("behind_by"),
        "files": [{"filename": f["filename"]} for f in c.get("files") or []],
        "base_commit": {"commit": {"committer": {"date": date}}},
    }


_RUN_FIELDS = ("name", "status", "conclusion", "event", "head_branch", "head_sha", "created_at", "html_url")


def _slim_runs(res: dict) -> dict:
    return {"workflow_runs": [{k: r.get(k) for k in _RUN_FIELDS} for r in res.get("workflow_runs") or []]}


def compare(gh: GitHub, repo: str, base: str, head: str) -> dict | None:
    """head against base. Kept for good when both are commit ids (they never change)."""
    fixed = all(re.fullmatch(r"[0-9a-f]{40}", x) for x in (base, head))
    return gh.get(f"repos/{repo}/compare/{base}...{head}", ttl=None if fixed else GITHUB_TTL, keep=_slim_compare)


def _branch(gh: GitHub, repo: str, name: str) -> dict | None:
    b = gh.get(f"repos/{repo}/branches/{name}")
    if not b:
        return None
    c = b["commit"]
    return {"name": name, "sha": c["sha"], "date": c["commit"]["committer"]["date"],
            "message": first_line(c["commit"].get("message"))}


def first_line(message: str | None, limit: int = 90) -> str | None:
    """A commit's subject, cut to fit one line."""
    line = (message or "").strip().split("\n", 1)[0].strip()
    return (line[: limit - 1] + "…" if len(line) > limit else line) or None


def _run(r: dict) -> dict:
    return {
        "workflow": r.get("name"), "status": r.get("status"), "conclusion": r.get("conclusion"),
        "branch": r.get("head_branch"), "sha": (r.get("head_sha") or "")[:7], "at": r.get("created_at"),
        "url": r.get("html_url"),
    }


def _latest_runs(res: dict | None, sha: str | None = None) -> list[dict]:
    """The latest run of each workflow (of one commit, given its sha), by workflow name."""
    seen, out = set(), []
    for r in (res or {}).get("workflow_runs", []):  # newest first
        if r.get("name") in seen or (sha and r.get("head_sha") != sha):
            continue
        seen.add(r.get("name"))
        out.append(_run(r))
    return sorted(out, key=lambda r: r["workflow"] or "")


def branches(gh: GitHub, repo: str) -> tuple[dict | None, dict | None, str]:
    """(development, main, the branch work lands on): a repo with no development works on main."""
    dev = _branch(gh, repo, DEV)
    live = _branch(gh, repo, LIVE)
    return dev, live, DEV if dev else LIVE


def repo_status(gh: GitHub, app: App) -> dict:
    """Branches, CI, promotion and (for a mobile app) releases of the app's repo."""
    repo = app.github
    dev, live, work = branches(gh, repo)
    out: dict = {"repo": repo, "development": dev, "main": live, "work": work, "promote": None, "ci": [], "mainCi": [], "mobile": None}

    if dev and live:
        c = compare(gh, repo, live["sha"], dev["sha"])
        if c:
            out["promote"] = {"ahead": c["ahead_by"], "behind": c["behind_by"],
                              "backendChanged": _under(c.get("files") or [], app.backend_dir) if c["ahead_by"] else False}

    head = dev or live
    # pushes and manual reruns (a push touching no watched path runs nothing; a dispatch fixes that)
    runs = (gh.get(f"repos/{repo}/actions/runs?branch={work}&per_page=40", keep=_slim_runs) or {}).get("workflow_runs", [])
    out["ci"] = _latest_runs({"workflow_runs": [r for r in runs if r.get("event") in CI_EVENTS]})
    # main has no CI of its own (it only takes development's commits): the branch pushes of its commit
    # (not a release tag's run)
    if live and work != LIVE:
        sha = live["sha"]
        res = gh.get(f"repos/{repo}/actions/runs?head_sha={sha}&event=push&per_page=40", keep=_slim_runs) or {}
        pushes = [r for r in res.get("workflow_runs", []) if not (r.get("head_branch") or "").startswith("v")]
        out["mainCi"] = _latest_runs({"workflow_runs": pushes}, sha)

    if app.flutter_dir and head:
        pubspec = gh.get(f"repos/{repo}/contents/{app.flutter_dir}/pubspec.yaml?ref={head['sha']}", ttl=None, raw=True)
        refs = gh.get(f"repos/{repo}/git/matching-refs/tags/v") or []
        tags = latest_tags([r["ref"].removeprefix("refs/tags/") for r in refs])
        since = None
        if tags["public"]:
            c = compare(gh, repo, tags["public"], head["sha"])
            if c:
                since = {
                    "ahead": c["ahead_by"],
                    "appChanged": _under(c.get("files") or [], app.flutter_dir) if c["ahead_by"] else False,
                    "releasedAt": c["base_commit"]["commit"]["committer"]["date"],
                }
        release_runs = (gh.get(f"repos/{repo}/actions/workflows/release.yml/runs?per_page=1", keep=_slim_runs) or {}).get("workflow_runs", [])
        out["mobile"] = {
            "version": pubspec_version(pubspec),
            "public": tags["public"],
            "beta": tags["beta"],
            "sinceRelease": since,
            "release": _run(release_runs[0]) if release_runs else None,
        }
    return out


def min_app_version(app: App) -> str | None:
    """The oldest app version the API lets in (shared/app_update); None when it cannot be read."""
    if not app.base_api or not app.base_api.startswith("https://"):
        return None
    try:
        req = urllib.request.Request(f"{app.base_api}/api/v1/config/app-version",
                                     headers={"User-Agent": "learnfromdata-platform"})
        with urllib.request.urlopen(req, timeout=PING_TIMEOUT) as res:
            value = json.loads(res.read()).get("min_app_version")
            return value if isinstance(value, str) else None
    except Exception:  # noqa: BLE001 - a key-protected or unreachable API simply has none shown
        return None


# ---- services


def ping(url: str) -> dict:
    """Is it up: any answer below 500 within the timeout."""
    start = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "learnfromdata-platform"})
    try:
        with urllib.request.urlopen(req, timeout=PING_TIMEOUT) as res:
            code = res.status
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception:  # noqa: BLE001 - timeouts, DNS, TLS: down
        return {"up": False, "code": None, "ms": None}
    return {"up": code < 500, "code": code, "ms": round((time.monotonic() - start) * 1000)}


def _newest(deployments: list[dict]) -> dict | None:
    return max(deployments, key=lambda d: d.get("createdAt") or "") if deployments else None


def service_row(env: dict, inst: dict) -> dict:
    """One service in one environment, without its domain (the page is public)."""
    active = _newest(inst.get("activeDeployments") or [])
    latest = inst.get("latestDeployment")
    meta = (active or {}).get("meta") or {}
    pending = None
    if latest and latest.get("status") not in IGNORED and latest.get("status") != "SUCCESS" and (
            not active or (latest.get("createdAt") or "") > (active.get("createdAt") or "")):
        pending = latest["status"]
    if pending in IN_FLIGHT:
        state = "deploying"
    elif active and active.get("status") in BROKEN:
        state = "crashed"
    elif pending in BROKEN:
        state = "failed"  # the last deploy failed; the one before it still runs
    elif active and active.get("status") == "SLEEPING":
        state = "sleeping"
    elif active:
        state = "running"
    else:
        state = "none"
    source = inst.get("source") or {}
    domains = inst.get("domains") or {}
    domain = next((d["domain"] for d in (domains.get("customDomains") or []) + (domains.get("serviceDomains") or [])
                   if d.get("domain")), None)
    return {
        "service": inst["serviceName"],
        "environment": env["name"],
        "state": state,
        "pending": pending,
        "deployedAt": (active or {}).get("createdAt"),
        "repo": source.get("repo"),
        "image": bool(source.get("image")) and not source.get("repo"),
        "folder": (inst.get("rootDirectory") or "").strip("/") or None,
        "watch": [p for p in inst.get("watchPatterns") or [] if p.strip()],
        "branch": meta.get("branch"),
        "sha": meta.get("commitHash"),
        "message": first_line(meta.get("commitMessage")),
        "cron": bool(inst.get("cronSchedule")),
        "_url": f"https://{domain}{inst.get('healthcheckPath') or '/'}" if domain and not inst.get("cronSchedule") else None,
    }


def drift(gh: GitHub, row: dict, heads: dict[tuple[str, str], dict | None]) -> dict | None:
    """How far the running commit is behind its branch, counting only changes in the service's folder."""
    if not (row["repo"] and row["branch"] and row["sha"]):
        return None
    head = heads.get((row["repo"], row["branch"]))
    if not head:
        return None
    if head["sha"] == row["sha"]:
        return {"behind": 0, "changed": False}
    c = compare(gh, row["repo"], row["sha"], head["sha"])
    if not c:
        # The commit is no longer in the branch's history (it was rewritten since that deploy):
        # whether the service's folder holds the same code says whether it is behind.
        folders = _watch_dirs(row.get("watch") or []) or [row["folder"]]
        trees = [(folder_tree(gh, row["repo"], row["sha"], f), folder_tree(gh, row["repo"], head["sha"], f)) for f in folders]
        if not all(mine and theirs for mine, theirs in trees):
            return None
        return {"behind": None, "changed": any(mine != theirs for mine, theirs in trees), "rewritten": True}
    changed = _under(c.get("files") or [], row["folder"], row.get("watch"))
    return {"behind": c["ahead_by"], "changed": changed}


def folder_tree(gh: GitHub, repo: str, sha: str, folder: str | None) -> str | None:
    """The git tree id of a folder at a commit (the whole repo without a folder): equal ids, equal code."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        commit = gh.get(f"repos/{repo}/commits/{sha}", ttl=None, keep=lambda c: {"sha": c["sha"]})
        if not commit:
            return None
        sha = commit["sha"]
    if not folder:
        commit = gh.get(f"repos/{repo}/git/commits/{sha}", ttl=None, keep=lambda c: {"tree": {"sha": c["tree"]["sha"]}})
        return commit["tree"]["sha"] if commit else None
    parent, _, name = folder.rpartition("/")
    entries = gh.get(f"repos/{repo}/contents/{parent}?ref={sha}" if parent else f"repos/{repo}/contents?ref={sha}", ttl=None,
                     keep=lambda es: [{k: e.get(k) for k in ("name", "type", "sha")} for e in es] if isinstance(es, list) else [])
    return next((e["sha"] for e in entries or [] if e.get("name") == name and e.get("type") == "dir"), None)


# ---- the three parts, each fetched and cached on its own (the page shows each as it comes)


def _app_head(app: App) -> dict:
    return {"slug": app.slug, "name": app.name, "color": app.color, "mobile": bool(app.flutter_dir)}


def collect_services(railway: Railway, gh: GitHub, now: datetime | None = None) -> dict:
    """Every Railway service per app: what it runs, against its branch, and whether it answers."""
    now = now or datetime.now(timezone.utc)
    errors: list[str] = []
    try:
        projects = {p["id"]: p for p in railway.instances(PROJECTS)}
    except RailwayError as e:
        errors.append(f"Railway: {e}")
        projects = {}

    rows: dict[str, list[dict]] = {a.slug: [] for a in APPS}
    for app in APPS:
        project = projects.get(app.project_id)
        for e in (project or {}).get("environments", {}).get("edges", []):
            env = e["node"]
            if env.get("isEphemeral"):
                continue
            # the environment's canvas on Railway: what the Status badges link to
            canvas = f"https://railway.com/project/{app.project_id}?environmentId={env.get('id')}"
            for i in env.get("serviceInstances", {}).get("edges", []):
                rows[app.slug].append({**service_row(env, i["node"]), "railway": canvas})

    all_rows = [r for rs in rows.values() for r in rs]
    with ThreadPoolExecutor(max_workers=16) as pool:
        pings = [(r, pool.submit(ping, r["_url"])) for r in all_rows if r["_url"]]
        # every branch a service runs from, read once
        branches = {(r["repo"], r["branch"]) for r in all_rows if r["repo"] and r["branch"]}
        head_futs = {k: pool.submit(_branch, gh, *k) for k in branches}
        heads = {}
        for k, f in head_futs.items():
            try:
                heads[k] = f.result()
            except GitHubError as e:
                errors.append(str(e))
                heads[k] = None
        drifts = [(r, pool.submit(drift, gh, r, heads)) for r in all_rows]
        for r, f in pings:
            r["health"] = f.result()
        for r, f in drifts:
            try:
                r["drift"] = f.result()
            except GitHubError as e:
                errors.append(str(e))
                r["drift"] = None

    env_order = {"production": 0, "staging": 1}
    apps_out = []
    for app in APPS:
        for r in rows[app.slug]:
            r.pop("_url")
            r.setdefault("health", None)
            r["sha"] = (r["sha"] or "")[:7] or None
        rows[app.slug].sort(key=lambda r: (r["image"], r["service"].lower(), env_order.get(r["environment"], 9), r["environment"]))
        apps_out.append({**_app_head(app), "services": rows[app.slug]})
    return {"generatedAt": now.isoformat(), "apps": apps_out, "errors": list(dict.fromkeys(errors))}


def collect_repos(gh: GitHub, now: datetime | None = None) -> dict:
    """Each app's repo: its branches, what waits to be promoted, CI, and the mobile app's version and tags."""
    now = now or datetime.now(timezone.utc)
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {a.slug: pool.submit(repo_status, gh, a) for a in APPS if a.github}
        out = {}
        for slug, f in futs.items():
            try:
                out[slug] = f.result()
            except GitHubError as e:
                errors.append(f"{slug}: {e}")
                out[slug] = None
    return {"generatedAt": now.isoformat(), "apps": [{**_app_head(a), "repo": out.get(a.slug)} for a in APPS],
            "errors": list(dict.fromkeys(errors))}


# Which release tag a store build came from, per kind of build: a store's own tag first
# (v1.4.2-ios), then the one for both stores (v1.4.2); a testing build may be a beta.
PREFER = {
    "ios": ["-ios", ""],
    "ios-build": ["-ios", "", "-ios-beta", "-beta"],
    "android": ["-android", ""],
    "android-test": ["-android-beta", "-beta", "-android", ""],
}


def tag_commit(gh: GitHub, repo: str, name: str | None, kind: str) -> dict | None:
    """The release tag and commit of a store version ("1.4.8", or Play's "33 (1.0.17)")."""
    m = re.search(r"\d+\.\d+\.\d+", name or "")
    if not m:
        return None
    refs = gh.get(f"repos/{repo}/git/matching-refs/tags/v{m[0]}") or []
    objects = {r["ref"].removeprefix("refs/tags/"): r["object"] for r in refs}
    for suffix in PREFER[kind]:
        obj = objects.get(f"v{m[0]}{suffix}")
        if not obj:
            continue
        sha = obj["sha"]
        if obj["type"] == "tag":  # an annotated tag: its commit
            tag = gh.get(f"repos/{repo}/git/tags/{sha}", ttl=None, keep=lambda t: {"object": {"sha": t["object"]["sha"]}})
            sha = tag["object"]["sha"] if tag else None
        return {"tag": f"v{m[0]}{suffix}", "sha": sha} if sha else None
    return None


def behind_head(gh: GitHub, repo: str, sha: str, head: dict | None, folder: str | None) -> dict:
    """How many commits a branch head (development, main) has that this commit lacks, and whether they
    touch the folder."""
    if not head:
        return {}
    if sha == head["sha"]:
        return {"behind": 0, "changed": False}
    c = compare(gh, repo, sha, head["sha"])
    if not c:
        return {}
    return {"behind": c["ahead_by"], "changed": _under(c.get("files") or [], folder) if c["ahead_by"] else False}


def store_commits(gh: GitHub, app: App, stores: dict) -> None:
    """Each store build's release tag and commit, and how far its branch has moved on since (in place).
    A public release ships what main holds (shared/deploy, make release), so live and in-review builds
    are checked against main; test builds (TestFlight, Play's test tracks) against development."""
    dev, live, work = branches(gh, app.github)

    def resolve(name: str | None, kind: str) -> dict | None:
        found = tag_commit(gh, app.github, name, kind)
        if not found:
            return None
        ref, head = (LIVE, live) if live and kind in ("ios", "android") else (work, dev or live)
        return {**found, "sha": found["sha"][:7], "ref": ref,
                **behind_head(gh, app.github, found["sha"], head, app.flutter_dir)}

    def put(target: dict | None, name: str | None, kind: str) -> None:
        if target is not None:
            target["commit"] = resolve(name, kind)

    ios = stores.get("ios")
    if ios:
        ios["liveCommit"] = resolve(ios.get("live"), "ios")
        put(ios.get("latest"), (ios.get("latest") or {}).get("version"), "ios")
        put(ios.get("build"), (ios.get("build") or {}).get("version"), "ios-build")
    for track, release in (stores.get("android") or {}).items():
        put(release, release.get("name"), "android" if track == "production" else "android-test")


def _stores_of(gh: GitHub, app: App) -> tuple[dict, list[str]]:
    workflow = gh.get(f"repos/{app.github}/contents/.github/workflows/release.yml", ttl=3600, raw=True)
    stores, errors = store_status(workflow)
    try:
        store_commits(gh, app, stores)
    except GitHubError as e:
        errors.append(f"{app.slug}: {e}")
    return {**stores, "minAppVersion": min_app_version(app)}, errors


def collect_stores(gh: GitHub, now: datetime | None = None) -> dict:
    """What the App Store and Google Play have of each mobile app (app/stores.py)."""
    now = now or datetime.now(timezone.utc)
    errors: list[str] = []
    mobile = [a for a in APPS if a.flutter_dir and a.github]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {a.slug: pool.submit(_stores_of, gh, a) for a in mobile}
        out = {}
        for slug, f in futs.items():
            try:
                out[slug], errs = f.result()
                errors.extend(errs)
            except GitHubError as e:
                errors.append(f"{slug}: {e}")
                out[slug] = None
    return {"generatedAt": now.isoformat(), "apps": [{**_app_head(a), "stores": out.get(a.slug)} for a in APPS],
            "errors": list(dict.fromkeys(errors))}
