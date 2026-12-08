"""Media storage for the Learn from Data apps (see ../SPEC.md).

One Cloudflare R2 bucket per app (S3 API), public through the app's media
domain. Without a bucket (local runs, tests) files go to a local directory.
"""
from __future__ import annotations

from .store import CACHE_CONTROL, GZIP_EXTENSIONS, Cache, MediaConfig, MediaStore, content_type_for, gzips

__all__ = ["CACHE_CONTROL", "GZIP_EXTENSIONS", "Cache", "MediaConfig", "MediaStore", "content_type_for", "gzips"]
