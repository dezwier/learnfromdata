import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_media import MediaConfig, MediaStore
from lfd_media.fastapi import media_router


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.encodings = {}
        self.puts = []

    def put_object(self, Bucket, Key, Body, ContentType, **extra):
        self.objects[Key] = Body
        self.encodings[Key] = extra.get("ContentEncoding")
        self.puts.append((Bucket, Key, ContentType, extra))

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            err = Exception("missing")
            err.response = {"Error": {"Code": "NoSuchKey"}}
            raise err
        return {"Body": io.BytesIO(self.objects[Key]), "ContentEncoding": self.encodings.get(Key)}

    def head_object(self, Bucket, Key):
        self.get_object(Bucket, Key)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://signed/{Params['Bucket']}/{Params['Key']}?exp={ExpiresIn}"

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 2]
        more = start + 2 < len(keys)
        return {"Contents": [{"Key": k} for k in page], "IsTruncated": more,
                "NextContinuationToken": str(start + 2) if more else None}


BUCKET = MediaConfig(bucket="x-media", access_key_id="k", secret_access_key="s",
                     endpoint_url="https://acc.r2.cloudflarestorage.com", public_url="https://media.example.org/")


def test_local_store(tmp_path):
    store = MediaStore(MediaConfig(local_dir=str(tmp_path)))
    assert not store.uses_bucket
    store.put("/a/b.webp?v=3", b"img")
    assert store.get("a/b.webp") == b"img"
    assert store.exists("a/b.webp")
    assert [k for k, _ in store.list("a/")] == ["a/b.webp"]
    assert store.url("a/b.webp") is None
    assert store.delete("a/b.webp") and store.get("a/b.webp") is None


def test_keys_cannot_escape(tmp_path):
    store = MediaStore(MediaConfig(local_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        store.put("../secret", b"x")
    with pytest.raises(ValueError):
        store.put("", b"x")


def test_bucket_store():
    s3 = FakeS3()
    store = MediaStore(BUCKET, client=s3)
    store.put("gpx/1/2.gpx", b"<gpx/>")
    assert s3.puts[0][2] == "application/gpx+xml"
    assert s3.puts[0][3]["CacheControl"].startswith("public")
    for i in range(3):
        store.put(f"img/{i}.jpg", b"j")
    assert [k for k, _ in store.list("img/")] == ["img/0.jpg", "img/1.jpg", "img/2.jpg"]
    assert store.get("img/9.jpg") is None and not store.exists("img/9.jpg")
    assert store.url("img/0.jpg", version=5) == "https://media.example.org/img/0.jpg?v=5"
    assert store.delete("img/0.jpg") and not store.exists("img/0.jpg")


def test_from_env(monkeypatch):
    monkeypatch.setenv("MEDIA_BUCKET", "b")
    monkeypatch.setenv("MEDIA_PUBLIC_URL", "https://m.example.org")
    monkeypatch.setenv("MEDIA_LOCAL_DIR", " ")
    config = MediaConfig.from_env(local_dir="/data/media")
    assert config.bucket == "b" and config.public_url == "https://m.example.org"
    assert config.local_dir == "/data/media" and not config.uses_bucket


def test_router_redirects_or_serves(tmp_path):
    local = MediaStore(MediaConfig(local_dir=str(tmp_path)))
    local.put("users/u.jpg", b"jpeg")
    app = FastAPI()
    app.include_router(media_router(local, "/media/users", "users/"))
    client = TestClient(app)
    r = client.get("/media/users/u.jpg")
    assert r.status_code == 200 and r.content == b"jpeg" and r.headers["content-type"] == "image/jpeg"
    assert client.get("/media/users/missing.jpg").status_code == 404

    remote = MediaStore(BUCKET, client=FakeS3())
    app = FastAPI()
    app.include_router(media_router(remote, "/media/users", "users/"))
    r = TestClient(app).get("/media/users/u.jpg", follow_redirects=False)
    assert r.status_code == 301
    assert r.headers["location"] == "https://media.example.org/users/u.jpg"


def test_signed_url(tmp_path):
    assert MediaStore(MediaConfig(local_dir=str(tmp_path))).signed_url("a.jpg") is None
    store = MediaStore(BUCKET, client=FakeS3())
    assert store.signed_url("/uploads/a.jpg", expires_in=60) == "https://signed/x-media/uploads/a.jpg?exp=60"


def test_serve_by_cache_policy(tmp_path):
    from lfd_media import Cache
    from lfd_media.fastapi import serve

    remote = MediaStore(BUCKET, client=FakeS3())
    rewritten = serve(remote, "nodes/1/full.png", cache=Cache.DAY)
    assert rewritten.status_code == 302 and rewritten.headers["cache-control"] == Cache.DAY
    private = serve(remote, "uploads/a.jpg", private=True)
    assert private.status_code == 302 and "signed" in private.headers["location"]
    assert "cache-control" not in private.headers  # a signed link must not be cached past its life

    local = MediaStore(MediaConfig(local_dir=str(tmp_path)))
    local.put("uploads/a.jpg", b"jpeg")
    mine = serve(local, "uploads/a.jpg", private=True)
    assert mine.status_code == 200 and mine.headers["cache-control"] == Cache.PRIVATE
    assert serve(local, "uploads/missing.jpg") is None
    remote.put("nodes/2/full.png", b"png", cache_control=Cache.DAY)
    direct = serve(remote, "nodes/2/full.png", cache=Cache.DAY, redirect=False)
    assert direct.status_code == 200 and direct.body == b"png"
    assert serve(remote, "nodes/3/full.png", redirect=False) is None
