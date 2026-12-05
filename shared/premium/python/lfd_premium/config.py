"""What differs per app: its products and its store keys."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class StoreConfig:
    product_ids: frozenset[str]
    apple_bundle_id: str = ""
    apple_shared_secret: str = ""
    google_play_package_name: str = ""
    # Service account key JSON (or a path to it) with access to the app in Play Console.
    google_play_credentials_json: str = ""

    @classmethod
    def from_env(cls, product_ids) -> "StoreConfig":
        """APPLE_BUNDLE_ID, APPLE_SHARED_SECRET, GOOGLE_PLAY_PACKAGE_NAME, GOOGLE_PLAY_CREDENTIALS_JSON."""
        env = lambda name: os.environ.get(name, "").strip()  # noqa: E731
        return cls(
            product_ids=frozenset(product_ids),
            apple_bundle_id=env("APPLE_BUNDLE_ID"),
            apple_shared_secret=env("APPLE_SHARED_SECRET"),
            google_play_package_name=env("GOOGLE_PLAY_PACKAGE_NAME"),
            google_play_credentials_json=env("GOOGLE_PLAY_CREDENTIALS_JSON"),
        )
