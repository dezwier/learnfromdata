"""The stores, for the Status view: what Apple and Google have of each mobile app.

Read with the same keys the releases use (shared/deploy: `deploy secrets` puts them on each app
repo; `deploy monitoring-secrets` puts them here), under the same names:
- App Store Connect: ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_P8 (the AuthKey_*.p8, raw or base64).
  The App Store versions (live, in review, rejected, ...) and the newest build (TestFlight).
- Google Play: PLAY_SERVICE_ACCOUNT_JSON (raw or base64). Each track's newest release, read in a
  Play edit that is opened and deleted again, never committed.
Only reads. Each app's bundle id and package name come from its release workflow
(`.github/workflows/release.yml`: `bundle-id`, `package-name`).
"""
import base64
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ASC = "https://api.appstoreconnect.apple.com/v1"
PLAY = "https://androidpublisher.googleapis.com/androidpublisher/v3/applications"
PLAY_SCOPE = "https://www.googleapis.com/auth/androidpublisher"
STORE_TTL = 300
KEEP_LAST = 3600  # a failed read serves the last good one for up to an hour
log = logging.getLogger(__name__)
TRACKS = ["production", "beta", "alpha", "internal"]


class StoreError(Exception):
    pass


def _secret(name: str) -> str:
    """A key that may be stored raw or as base64 (multi-line files keep better as base64)."""
    raw = os.getenv(name, "").strip()
    if not raw or raw.startswith(("{", "-----")):
        return raw
    try:
        return base64.b64decode(raw).decode()
    except Exception:  # noqa: BLE001 - not base64 after all
        return raw


def ios_configured() -> bool:
    return all(os.getenv(n, "").strip() for n in ("ASC_KEY_ID", "ASC_ISSUER_ID", "ASC_KEY_P8"))


def android_configured() -> bool:
    return bool(os.getenv("PLAY_SERVICE_ACCOUNT_JSON", "").strip())


_cache: dict[str, tuple[float, object]] = {}
_lock = threading.Lock()


def _cached(key: str, fn):
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < STORE_TTL:
            return hit[1]
    try:
        value = fn()
    except Exception as e:
        # a store hiccup (Play invalidates an edit when another one opens) keeps the last good read
        if hit and time.time() - hit[0] < KEEP_LAST:
            log.warning("%s: %s; serving the read from %d s ago", key, e, time.time() - hit[0])
            return hit[1]
        raise
    with _lock:
        _cache[key] = (time.time(), value)
    return value


# ---- App Store Connect


def _asc_token() -> str:
    import jwt  # PyJWT, with cryptography for ES256

    now = int(time.time())
    return jwt.encode(
        {"iss": os.environ["ASC_ISSUER_ID"].strip(), "iat": now, "exp": now + 900, "aud": "appstoreconnect-v1"},
        _secret("ASC_KEY_P8"), algorithm="ES256", headers={"kid": os.environ["ASC_KEY_ID"].strip(), "typ": "JWT"},
    )


def _asc_get(path: str, params: dict, token: str) -> dict:
    url = f"{ASC}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "learnfromdata-platform"})
    try:
        with urllib.request.urlopen(req, timeout=20) as res:
            return json.loads(res.read())
    except urllib.error.HTTPError as e:
        raise StoreError(f"App Store Connect: HTTP {e.code} for {path}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise StoreError(f"App Store Connect unreachable: {e}") from e


def ios_status(bundle_id: str) -> dict | None:
    """{live, latest: {version, state}, build: {version, build, state, at}}; None: no such app."""
    def read():
        token = _asc_token()
        apps = _asc_get("apps", {"filter[bundleId]": bundle_id, "fields[apps]": "bundleId"}, token)["data"]
        app = next((a for a in apps if a["attributes"]["bundleId"] == bundle_id), None)
        if not app:
            return None
        versions = _asc_get(f"apps/{app['id']}/appStoreVersions", {
            "filter[platform]": "IOS", "limit": 10,
            "fields[appStoreVersions]": "versionString,appStoreState,appVersionState,createdDate",
        }, token)["data"]
        versions = sorted((v["attributes"] for v in versions), key=lambda v: v.get("createdDate") or "", reverse=True)
        live = next((v["versionString"] for v in versions if v.get("appStoreState") == "READY_FOR_SALE"), None)
        newest = versions[0] if versions else None
        builds = _asc_get("builds", {
            "filter[app]": app["id"], "sort": "-uploadedDate", "limit": 1, "include": "preReleaseVersion",
            "fields[builds]": "version,uploadedDate,processingState,preReleaseVersion",
            "fields[preReleaseVersions]": "version",
        }, token)
        build = None
        if builds["data"]:
            b = builds["data"][0]
            marketing = next((i["attributes"]["version"] for i in builds.get("included", [])
                              if i["type"] == "preReleaseVersions"), None)
            build = {"version": marketing, "build": b["attributes"].get("version"),
                     "state": b["attributes"].get("processingState"), "at": b["attributes"].get("uploadedDate")}
        return {
            "appId": app["id"],  # the App Store's numeric id: apps.apple.com/app/id<appId>
            "live": live,
            "latest": {"version": newest["versionString"], "state": newest.get("appStoreState") or newest.get("appVersionState")} if newest else None,
            "build": build,
        }
    return _cached(f"ios:{bundle_id}", read)


# ---- Google Play


def _play_session():
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    info = json.loads(_secret("PLAY_SERVICE_ACCOUNT_JSON"))
    return AuthorizedSession(service_account.Credentials.from_service_account_info(info, scopes=[PLAY_SCOPE]))


def android_status(package: str) -> dict | None:
    """{track: {name, codes, status, fraction}} with each track's newest release; None: no such app."""
    def once(s):
        base = f"{PLAY}/{package}/edits"
        r = s.post(base, json={}, timeout=20)
        if r.status_code == 404:
            return None
        if not r.ok:
            raise StoreError(f"Google Play: HTTP {r.status_code} opening an edit{_why(r)}")
        edit = r.json()["id"]
        try:
            t = s.get(f"{base}/{edit}/tracks", timeout=20)
            if not t.ok:
                raise StoreError(f"Google Play: HTTP {t.status_code} for tracks{_why(t)}")
            tracks = t.json().get("tracks", [])
        finally:
            s.delete(f"{base}/{edit}", timeout=20)  # never committed
        return play_tracks(tracks)

    def read():
        # An edit is dropped when another one opens for the same app (a second instance during a
        # deploy, a release running): a 400 or 409 then, so open a fresh one and try again.
        s = _play_session()
        try:
            for attempt in range(3):
                try:
                    return once(s)
                except StoreError as e:
                    if attempt == 2 or not any(f"HTTP {c}" in str(e) for c in (400, 409)):
                        raise
                    time.sleep(1.5 * (attempt + 1))
        finally:
            if hasattr(s, "close"):
                s.close()  # one left open every 5 minutes added up
    return _cached(f"android:{package}", read)


def _why(res) -> str:
    """Play's own reason, if it gave one."""
    try:
        msg = res.json().get("error", {}).get("message")
    except Exception:  # noqa: BLE001 - no JSON body
        msg = None
    return f" ({msg[:160]})" if msg else ""


def play_tracks(tracks: list[dict]) -> dict:
    """Each track's release that matters: the one rolling out (or halted), else the newest completed."""
    out = {}
    for t in tracks:
        releases = [r for r in t.get("releases") or [] if r.get("versionCodes")]  # an empty draft is nothing yet
        rank = {"inProgress": 0, "halted": 1, "completed": 2, "draft": 3}
        live = sorted(releases, key=lambda r: (rank.get(r.get("status"), 9),
                                               -max((int(c) for c in r.get("versionCodes") or ["0"]), default=0)))
        if not live:
            continue
        r = live[0]
        out[t["track"]] = {"name": r.get("name"), "codes": r.get("versionCodes") or [], "status": r.get("status"),
                           "fraction": r.get("userFraction")}
    return {k: out[k] for k in TRACKS if k in out} | {k: v for k, v in out.items() if k not in TRACKS}


# ---- per app


def release_ids(workflow: str | None) -> tuple[str | None, str | None]:
    """bundle-id and package-name from an app's release workflow."""
    def pick(key):
        m = re.search(rf"^\s*{key}:\s*([\w.\-]+)", workflow or "", re.M)
        return m[1] if m else None
    return pick("bundle-id"), pick("package-name")


def store_status(workflow: str | None) -> tuple[dict, list[str]]:
    """What both stores have of the app; errors apart. A store whose keys are not set is left out.
    `package` gives the Google Play page (play.google.com/store/apps/details?id=<package>)."""
    bundle, package = release_ids(workflow)
    out: dict = {"ios": None, "android": None, "package": package,
                 "iosConfigured": ios_configured(), "androidConfigured": android_configured()}
    errors = []
    if bundle and out["iosConfigured"]:
        try:
            out["ios"] = ios_status(bundle)
        except Exception as e:  # noqa: BLE001 - one store failing leaves the other
            errors.append(f"App Store ({bundle}): {e}")
    if package and out["androidConfigured"]:
        try:
            out["android"] = android_status(package)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Google Play ({package}): {e}")
    return out, errors
