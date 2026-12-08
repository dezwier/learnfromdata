from __future__ import annotations

import gzip
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

class Cache:
    """Cache-Control policies, by how a key's content can change."""

    # Never changes at its URL: new content gets a new key or a ``?v=`` bust. The default.
    PERMANENT = "public, max-age=31536000"
    # Rewritten in place under the same URL (regenerated images): kept a day.
    DAY = "public, max-age=86400"
    # One user's own file, served only after an access check: browsers only, no CDN.
    PRIVATE = "private, max-age=86400"


CACHE_CONTROL = Cache.PERMANENT  # older name of the default

_CONTENT_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "svg": "image/svg+xml",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "gpx": "application/gpx+xml",
    "json": "application/json",
    "geojson": "application/geo+json",
    "xml": "application/xml",
    "yaml": "application/yaml",
    "yml": "application/yaml",
    "csv": "text/csv",
    "txt": "text/plain",
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "heic": "image/heic",
    "pdf": "application/pdf",
}


# Text files are stored gzipped in the bucket (Content-Encoding: gzip): GPX, JSON and the
# like shrink 5-10x. Browsers and app HTTP clients unpack them; ``get`` does too.
GZIP_EXTENSIONS = {"gpx", "json", "geojson", "xml", "yaml", "yml", "csv", "txt", "svg"}


def gzips(key: str) -> bool:
    return (key.rsplit(".", 1)[-1].lower() if "." in key else "") in GZIP_EXTENSIONS


def content_type_for(key: str) -> str:
    ext = key.rsplit(".", 1)[-1].lower() if "." in key else ""
    return _CONTENT_TYPES.get(ext, "application/octet-stream")


@dataclass(frozen=True)
class MediaConfig:
    """Where an app's media lives. Empty bucket fields: the local directory."""

    bucket: str = ""
    endpoint_url: str = ""
    access_key_id: str = ""
    secret_access_key: str = ""
    region: str = "auto"
    # Public origin of the bucket, no trailing slash: https://media.talivo.org
    public_url: str = ""
    # Used without a bucket (local runs, tests).
    local_dir: str = "media"

    @classmethod
    def from_env(cls, prefix: str = "MEDIA_", **defaults: Any) -> "MediaConfig":
        """``MEDIA_BUCKET``, ``MEDIA_ENDPOINT_URL``, ``MEDIA_ACCESS_KEY_ID``,
        ``MEDIA_SECRET_ACCESS_KEY``, ``MEDIA_REGION``, ``MEDIA_PUBLIC_URL``,
        ``MEDIA_LOCAL_DIR``."""
        values = dict(defaults)
        for field in ("bucket", "endpoint_url", "access_key_id", "secret_access_key", "region", "public_url", "local_dir"):
            raw = os.getenv(prefix + field.upper())
            if raw is not None and raw.strip():
                values[field] = raw.strip()
        return cls(**values)

    @property
    def uses_bucket(self) -> bool:
        return bool(self.bucket and self.access_key_id and self.secret_access_key)


class MediaStore:
    """Put, read, list and delete media by key (``dinosaurs/v2/t-rex.webp``)."""

    def __init__(self, config: MediaConfig, *, client: Any = None) -> None:
        self.config = config
        self._client = client

    @property
    def uses_bucket(self) -> bool:
        return self.config.uses_bucket

    # -- keys and URLs --------------------------------------------------------

    @staticmethod
    def clean_key(key: str) -> str:
        key = (key or "").split("?", 1)[0].strip().lstrip("/")
        if not key or ".." in key.split("/"):
            raise ValueError(f"Invalid media key: {key!r}")
        return key

    def url(self, key: str, *, version: Optional[int] = None) -> Optional[str]:
        """Public URL of ``key``; None without a public origin (the app serves it)."""
        origin = self.config.public_url.rstrip("/")
        if not origin:
            return None
        url = f"{origin}/{self.clean_key(key)}"
        return f"{url}?v={version}" if version is not None else url

    def signed_url(self, key: str, *, expires_in: int = 3600) -> Optional[str]:
        """A temporary link to a private object (the bucket has no public origin).

        None without a bucket: the app serves the bytes itself (``get``).
        """
        if not self.uses_bucket:
            return None
        return self._s3().generate_presigned_url(
            "get_object",
            Params={"Bucket": self.config.bucket, "Key": self.clean_key(key)},
            ExpiresIn=expires_in,
        )

    # -- bucket client ----------------------------------------------------------

    def _s3(self):
        if self._client is None:
            import boto3
            from botocore.config import Config

            kwargs: dict = {
                "service_name": "s3",
                "aws_access_key_id": self.config.access_key_id,
                "aws_secret_access_key": self.config.secret_access_key,
                "region_name": self.config.region or "auto",
                "config": Config(s3={"addressing_style": "path"}),
            }
            if self.config.endpoint_url:
                kwargs["endpoint_url"] = self.config.endpoint_url
            self._client = boto3.client(**kwargs)
        return self._client

    def _path(self, key: str) -> Path:
        root = Path(self.config.local_dir).resolve()
        path = (root / key).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid media key: {key!r}")
        return path

    # -- operations ---------------------------------------------------------------

    def put(
        self,
        key: str,
        data: bytes,
        *,
        content_type: Optional[str] = None,
        cache_control: Optional[str] = CACHE_CONTROL,
    ) -> str:
        """Store ``data`` at ``key`` (overwrites). Raises on failure. Returns the key.

        Text files (``GZIP_EXTENSIONS``) go into the bucket gzipped."""
        key = self.clean_key(key)
        if self.uses_bucket:
            extra = {"CacheControl": cache_control} if cache_control else {}
            if gzips(key):
                data = gzip.compress(data, mtime=0)
                extra["ContentEncoding"] = "gzip"
            self._s3().put_object(
                Bucket=self.config.bucket,
                Key=key,
                Body=data,
                ContentType=content_type or content_type_for(key),
                **extra,
            )
            logger.info("media put %s (%s bytes)", key, len(data))
        else:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return key

    def get(self, key: str) -> Optional[bytes]:
        key = self.clean_key(key)
        if self.uses_bucket:
            try:
                resp = self._s3().get_object(Bucket=self.config.bucket, Key=key)
                data = resp["Body"].read()
                return gzip.decompress(data) if resp.get("ContentEncoding") == "gzip" else data
            except Exception as exc:  # noqa: BLE001 - missing and failing read alike
                if _status(exc) != 404:
                    logger.warning("media get %s failed", key, exc_info=True)
                return None
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def exists(self, key: str) -> bool:
        key = self.clean_key(key)
        if self.uses_bucket:
            try:
                self._s3().head_object(Bucket=self.config.bucket, Key=key)
                return True
            except Exception:  # noqa: BLE001
                return False
        return self._path(key).is_file()

    def delete(self, key: str) -> bool:
        """Delete ``key``; True when the store no longer has it."""
        key = self.clean_key(key)
        if self.uses_bucket:
            try:
                self._s3().delete_object(Bucket=self.config.bucket, Key=key)
                return True
            except Exception:  # noqa: BLE001
                logger.warning("media delete %s failed", key, exc_info=True)
                return False
        path = self._path(key)
        if path.is_file():
            path.unlink()
        return True

    def list(self, prefix: str = "") -> Iterator[tuple[str, Optional[datetime]]]:
        """(key, last modified) of every object under ``prefix``."""
        prefix = prefix.lstrip("/")
        if self.uses_bucket:
            token: Optional[str] = None
            while True:
                kwargs: dict = {"Bucket": self.config.bucket, "Prefix": prefix}
                if token:
                    kwargs["ContinuationToken"] = token
                resp = self._s3().list_objects_v2(**kwargs)
                for obj in resp.get("Contents") or []:
                    if obj.get("Key"):
                        yield str(obj["Key"]), obj.get("LastModified")
                token = resp.get("NextContinuationToken") if resp.get("IsTruncated") else None
                if not token:
                    return
        root = Path(self.config.local_dir).resolve()
        base = root / prefix if prefix else root
        start = base if base.is_dir() else base.parent
        if not start.is_dir():
            return
        for path in sorted(start.rglob("*")):
            if path.is_file():
                key = path.relative_to(root).as_posix()
                if key.startswith(prefix):
                    yield key, datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _status(exc: Exception) -> Optional[int]:
    try:
        code = exc.response["Error"]["Code"]  # type: ignore[attr-defined]
        return 404 if code in ("404", "NoSuchKey", "NotFound") else int(code)
    except Exception:  # noqa: BLE001
        return None
