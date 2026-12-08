"""Report screenshots: oriented, kept at full size up to a limit, stored as PNG."""

from __future__ import annotations

import io
import logging
import uuid
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MAX_SIDE = 8192


def prepare(data: bytes, *, max_side: int = MAX_SIDE) -> bytes:
    """EXIF orientation applied, aspect kept, scaled down only past ``max_side``; lossless PNG.

    Raises ``ValueError`` when ``data`` is not an image.
    """
    from PIL import Image, ImageOps

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        if img.mode == "P":
            img = img.convert("RGBA")
        elif img.mode not in ("RGB", "RGBA", "LA"):
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    except Exception as exc:  # noqa: BLE001 - any decoding failure is a bad upload
        raise ValueError(f"Invalid image file: {exc}") from exc
    out = io.BytesIO()
    img.save(out, format="PNG", compress_level=6)
    return out.getvalue()


class Screenshots:
    """Saves to a store with ``put(key, data, content_type=)`` and ``get(key)`` (an ``lfd_media.MediaStore``).

    ``fallback(ref)`` reads references the store does not have, such as files
    from before the app used the store.
    """

    def __init__(
        self,
        store: Any,
        *,
        prefix: str = "report-screenshots/",
        fallback: Optional[Callable[[str], Optional[bytes]]] = None,
    ) -> None:
        self.store = store
        self.prefix = prefix
        self.fallback = fallback

    def save(self, data: bytes) -> str:
        """Store the prepared image; returns its key (kept in ``image_url``)."""
        try:
            png = prepare(data)
        except ValueError as exc:
            from lfd_moderation.reports import ReportError

            raise ReportError(str(exc)) from exc
        return self.store.put(f"{self.prefix}{uuid.uuid4().hex}.png", png, content_type="image/png")

    def load(self, ref: str) -> Optional[bytes]:
        if self.fallback is not None:
            data = self.fallback(ref)
            if data is not None:
                return data
        try:
            return self.store.get(ref)
        except ValueError:
            return None

    def delete(self, refs) -> None:
        """Remove stored screenshots. Never raises: the report is already gone, and a file
        left behind is better than a failed request. Stores without ``delete`` keep them."""
        remove = getattr(self.store, "delete", None)
        if remove is None:
            logger.warning("report screenshots kept: the store has no delete (%d)", len(refs))
            return
        for ref in refs:
            try:
                remove(ref)
            except Exception:  # noqa: BLE001
                logger.exception("could not delete report screenshot %s", ref)
