#!/usr/bin/env python3
"""Mirror an app's production R2 media bucket into its staging bucket (deploy staging-refresh).

    staging_media.py <railway-project-id> <service>

Reads MEDIA_BUCKET, MEDIA_ENDPOINT_URL, MEDIA_ACCESS_KEY_ID and MEDIA_SECRET_ACCESS_KEY of <service>
(Talivo's older names: AWS_S3_BUCKET, AWS_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
in the production and the staging environment, copies every object staging lacks or holds a different
version of, and deletes what production no longer has. Each environment's own token is used for its own
bucket, so the objects pass through this machine. Refuses when staging has no bucket of its own.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time

import boto3
from botocore.config import Config


OLD_NAMES = {"MEDIA_BUCKET": "AWS_S3_BUCKET", "MEDIA_ENDPOINT_URL": "AWS_ENDPOINT_URL",
             "MEDIA_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID", "MEDIA_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY"}


def variables(project: str, env: str, service: str) -> dict[str, str]:
    out = subprocess.run(
        ["railway", "variables", "--json", "-p", project, "-e", env, "-s", service],
        capture_output=True, text=True, check=True,
    ).stdout
    v = json.loads(out)
    for new, old in OLD_NAMES.items():
        if new not in v and old in v:
            v[new] = v[old]
    return v


def client(v: dict[str, str]):
    return boto3.client(
        "s3",
        endpoint_url=v["MEDIA_ENDPOINT_URL"],
        aws_access_key_id=v["MEDIA_ACCESS_KEY_ID"],
        aws_secret_access_key=v["MEDIA_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(retries={"max_attempts": 5}),
    )


def objects(s3, bucket: str) -> dict[str, tuple[str, int]]:
    found = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            found[o["Key"]] = (o["ETag"], o["Size"])
    return found


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    project, service = sys.argv[1:]
    prod, stag = variables(project, "production", service), variables(project, "staging", service)
    src, dst = prod.get("MEDIA_BUCKET", "").strip(), stag.get("MEDIA_BUCKET", "").strip()
    if not dst:
        print("media: staging has no MEDIA_BUCKET; skipped (uploads go to the service's disk)")
        return
    if not src:
        sys.exit("media: production has no MEDIA_BUCKET")
    if dst == src or stag.get("MEDIA_ACCESS_KEY_ID") == prod.get("MEDIA_ACCESS_KEY_ID"):
        sys.exit(f"media: staging uses production's bucket or token ({dst}); give it its own")
    s3_src, s3_dst = client(prod), client(stag)
    have, want = objects(s3_dst, dst), objects(s3_src, src)
    copy = [k for k, meta in want.items() if have.get(k) != meta]
    gone = [k for k in have if k not in want]
    print(f"media: {src} -> {dst}: {len(want)} objects, {len(copy)} to copy, {len(gone)} to delete")
    def one(key: str) -> None:
        for attempt in range(4):
            try:
                obj = s3_src.get_object(Bucket=src, Key=key)
                extra = {k: obj[v] for k, v in (("ContentType", "ContentType"), ("CacheControl", "CacheControl"), ("ContentEncoding", "ContentEncoding")) if obj.get(v)}
                s3_dst.put_object(Bucket=dst, Key=key, Body=obj["Body"].read(), **extra)
                return
            except Exception:  # noqa: BLE001 - a dropped read; the last try raises
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(one, copy), 1):
            if i % 500 == 0:
                print(f"media: {i}/{len(copy)}", flush=True)
    for start in range(0, len(gone), 1000):
        s3_dst.delete_objects(Bucket=dst, Delete={"Objects": [{"Key": k} for k in gone[start:start + 1000]]})
    print("media: done")


if __name__ == "__main__":
    os.environ.setdefault("RAILWAY_CALLER", "deploy:staging-refresh")
    main()
