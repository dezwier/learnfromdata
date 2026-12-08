"""The apps' standard file formats (see ../SPEC.md, "Formats").

Images: WebP at quality 85, the size they came at up to 2048 px on the long side, turned
upright from their EXIF orientation, without their EXIF (location). On a phone it looks
the same as the PNG or JPEG it came from, at a tenth to a third of the bytes.
Thumbnails: the same, at most 512 px (or a 512 px centre square).
Videos: H.264/AAC MP4, at most 720 px on the short side and 30 frames a second, without
their metadata. Needs ffmpeg on the machine (Railpack: railpack.json deploy.aptPackages).
Text files (GPX, JSON, YAML, XML, CSV, SVG): stored gzipped; MediaStore does this itself.

Needs the ``images`` extra (Pillow, pillow-heif for iPhone HEIC photos).
"""

from __future__ import annotations

import io
import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

FULL_MAX_SIDE = 2048
THUMB_SIDE = 512
WEBP_QUALITY = 85

VIDEO_SHORT_SIDE = 720
VIDEO_MAX_FPS = 30
VIDEO_CRF = 26
VIDEO_TIMEOUT_S = 15 * 60
# The host shows ffmpeg all its cores (48 on Railway); a thread per core decoding 4K HDR
# iPhone video overruns a 1 GB service. Decoding on one thread and encoding on two peaks
# ~400 MB: let go of the video's bytes before calling video_mp4_file.
VIDEO_ENCODE_THREADS = 2

# Photos the standard turns into WebP. GIFs (maybe animated) and SVGs stay as they are.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v"}


def _open(data: bytes):
    from PIL import Image, ImageOps

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:  # pragma: no cover - HEIC needs it, the rest doesn't
        pass
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        image.load()
    return image.convert("RGBA" if image.has_transparency_data else "RGB")


def _webp(image, quality: int) -> bytes:
    out = io.BytesIO()
    image.save(out, "WEBP", quality=quality, method=6)
    return out.getvalue()


def image_webp(data: bytes, *, max_side: int = FULL_MAX_SIDE, quality: int = WEBP_QUALITY) -> bytes:
    """A photo or picture as the standard WebP (never enlarged). Raises if unreadable."""
    from PIL import Image

    image = _open(data)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return _webp(image, quality)


def thumbnail_webp(
    data: bytes, *, side: int = THUMB_SIDE, square: bool = False, quality: int = WEBP_QUALITY
) -> bytes:
    """A list or grid thumbnail: fits in ``side`` px, or its centre ``side`` px square."""
    from PIL import Image, ImageOps

    image = _open(data)
    if square:
        edge = min(side, *image.size)
        image = ImageOps.fit(image, (edge, edge), Image.Resampling.LANCZOS)
    else:
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
    return _webp(image, quality)


def webp_name(name: str) -> str:
    """``dir/abc.png`` -> ``dir/abc.webp``: the standard name of a converted image."""
    path = Path(name)
    return str(path.with_suffix(".webp")) if path.suffix else name + ".webp"


def standard_image(name: str, data: bytes) -> tuple[str, bytes]:
    """(name, bytes) to store for an uploaded image: the WebP, or the file as sent if
    it is a GIF or SVG, or can't be read (logged)."""
    if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
        return name, data
    try:
        return webp_name(name), image_webp(data)
    except Exception:  # noqa: BLE001 - an unreadable picture is still stored as sent
        logger.warning("could not convert image %s; keeping it as sent", name, exc_info=True)
        return name, data


_SCALE = (
    "scale="
    f"w='if(gte(iw,ih),-2,trunc(min({VIDEO_SHORT_SIDE},iw)/2)*2)':"
    f"h='if(gte(iw,ih),trunc(min({VIDEO_SHORT_SIDE},ih)/2)*2,-2)'"
)


def video_mp4(data: bytes) -> bytes:
    """A video as the standard MP4."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in"
        src.write_bytes(data)
        return video_mp4_file(src)


def video_mp4_file(src: Path) -> bytes:
    """video_mp4 for a video already on disk (the caller can let go of its bytes first)."""
    dst = src.with_name(src.name + ".out.mp4")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-threads", "1", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
        "-vf", _SCALE, "-filter_threads", "1", "-fpsmax", str(VIDEO_MAX_FPS),
        "-c:v", "libx264", "-threads", str(VIDEO_ENCODE_THREADS),
        "-preset", "veryfast", "-crf", str(VIDEO_CRF), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst),
    ]  # fmt: skip
    try:
        done = subprocess.run(command, capture_output=True, timeout=VIDEO_TIMEOUT_S)
        if done.returncode != 0:
            detail = done.stderr.decode(errors="replace")[-500:] or "no output (killed?)"
            raise RuntimeError(f"ffmpeg exited {done.returncode}: {detail}")
        return dst.read_bytes()
    finally:
        dst.unlink(missing_ok=True)


def mp4_name(name: str) -> str:
    path = Path(name)
    return str(path.with_suffix(".mp4")) if path.suffix else name + ".mp4"
