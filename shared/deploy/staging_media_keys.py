#!/usr/bin/env python3
"""Point every app's staging at its own R2 bucket: python3 staging_media_keys.py

Asks for the staging R2 token (Object Read & Write on the <bucket>-staging buckets only; the keys are
not echoed). Each staging service whose production twin has a media bucket gets MEDIA_BUCKET =
production's bucket + "-staging", production's MEDIA_ENDPOINT_URL and the staging token, and no
MEDIA_PUBLIC_URL: staging's buckets are private and the API serves the files. Talivo's older names
(AWS_*, ASSETS_BASE_URL) are removed in staging. The services redeploy; then run each app's
`make staging-refresh` to copy production's media into staging's bucket.
"""
from __future__ import annotations

import getpass
import json
import subprocess
import sys

PROJECTS = {
    "talivo": "5c0c57fd-3d88-4614-976e-9081d3026e4a",
    "mesozoica": "5d3b1c93-dc81-496e-96cb-dac829f0c673",
    "encyclopia": "1e9dd5da-db31-413a-a5d6-6924ce1d04f7",
    "cycletravels": "e6aae756-95ae-41c3-a72c-5f282b1c41b9",
}
OLD_NAMES = {"MEDIA_BUCKET": "AWS_S3_BUCKET", "MEDIA_ENDPOINT_URL": "AWS_ENDPOINT_URL",
             "MEDIA_REGION": "AWS_REGION", "MEDIA_PUBLIC_URL": "ASSETS_BASE_URL"}
STALE = ["AWS_S3_BUCKET", "AWS_ENDPOINT_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION",
         "ASSETS_BASE_URL", "MEDIA_PUBLIC_URL"]


def railway(*args: str, stdin: str | None = None) -> str:
    run = subprocess.run(["railway", *args], input=stdin, capture_output=True, text=True)
    if run.returncode:
        sys.exit(f"railway {' '.join(a for a in args if a != stdin)} failed: {(run.stderr or run.stdout).strip()}")
    return run.stdout


def services(project: str) -> list[str]:
    out = railway("api", "query($id: String!) { project(id: $id) { services { edges { node { name } } } } }",
                  "--variables", json.dumps({"id": project}))
    return [e["node"]["name"] for e in json.loads(out)["data"]["project"]["services"]["edges"]]


def variables(project: str, env: str, service: str) -> dict[str, str]:
    v = json.loads(railway("variables", "--json", "-p", project, "-e", env, "-s", service))
    for new, old in OLD_NAMES.items():
        v.setdefault(new, v.get(old, ""))
    return v


def main() -> None:
    key_id = getpass.getpass("Staging token Access Key ID: ").strip()
    secret = getpass.getpass("Staging token Secret Access Key: ").strip()
    if not key_id or not secret:
        sys.exit("both keys are needed")
    for app, project in PROJECTS.items():
        for service in services(project):
            prod = variables(project, "production", service)
            if not prod.get("MEDIA_BUCKET"):
                continue
            staging = json.loads(railway("variables", "--json", "-p", project, "-e", "staging", "-s", service))
            bucket = prod["MEDIA_BUCKET"] + "-staging"
            if key_id in (prod.get("MEDIA_ACCESS_KEY_ID"), prod.get("AWS_ACCESS_KEY_ID")):
                sys.exit("that is production's token; create a token for the -staging buckets only")
            target = ["-p", project, "-e", "staging", "-s", service]
            for name in STALE:
                if name in staging:
                    railway("variable", "delete", name, *target)
            railway("variable", "set", f"MEDIA_BUCKET={bucket}", f"MEDIA_ENDPOINT_URL={prod['MEDIA_ENDPOINT_URL']}",
                    f"MEDIA_REGION={prod.get('MEDIA_REGION') or 'auto'}", "--skip-deploys", *target)
            railway("variable", "set", "MEDIA_ACCESS_KEY_ID", "--stdin", "--skip-deploys", *target, stdin=key_id)
            railway("variable", "set", "MEDIA_SECRET_ACCESS_KEY", "--stdin", "--skip-deploys", *target, stdin=secret)
            railway("redeploy", "-y", *target)
            print(f"{app}: {service} -> {bucket}")
    print("done; now run `make staging-refresh` in each app to copy production's media")


if __name__ == "__main__":
    main()
