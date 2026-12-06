"""Shaping images to an app's sizes: crop to an aspect ratio, cap the size, encode."""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps


@dataclass(frozen=True)
class Shape:
    """What one stored image looks like. Never upscales."""

    aspect: tuple[int, int] | None = None  # (width, height), e.g. (3, 4); None keeps the ratio
    max_width: int | None = None
    max_height: int | None = None
    format: str = "PNG"  # or "JPEG"
    quality: int = 85  # JPEG only


def open_rgb(raw: bytes) -> Image.Image:
    """Decode, apply the EXIF rotation, convert to RGB."""
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB") if image.mode != "RGB" else image.copy()


def crop_to_aspect(image: Image.Image, aspect: tuple[int, int]) -> Image.Image:
    """Centre crop to width:height."""
    width, height = image.size
    target = aspect[0] / aspect[1]
    if abs(width / height - target) < 0.01:
        return image
    if width / height > target:
        new_width = int(height * target)
        left = (width - new_width) // 2
        return image.crop((left, 0, left + new_width, height))
    new_height = int(width / target)
    top = (height - new_height) // 2
    return image.crop((0, top, width, top + new_height))


def fit(image: Image.Image, max_width: int | None, max_height: int | None) -> Image.Image:
    """Scale down to fit inside the box; never up."""
    width, height = image.size
    scale = min((max_width or width) / width, (max_height or height) / height, 1.0)
    if scale >= 1.0:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def render(raw: bytes | Image.Image, shape: Shape) -> bytes:
    """The stored bytes for one shape."""
    image = open_rgb(raw) if isinstance(raw, (bytes, bytearray)) else raw
    if shape.aspect:
        image = crop_to_aspect(image, shape.aspect)
    image = fit(image, shape.max_width, shape.max_height)
    buffer = io.BytesIO()
    if shape.format.upper() in ("JPEG", "JPG"):
        image.save(buffer, format="JPEG", quality=shape.quality, optimize=True)
    else:
        image.save(buffer, format=shape.format.upper(), optimize=True)
    return buffer.getvalue()


def render_all(raw: bytes, shapes: dict[str, Shape]) -> dict[str, bytes]:
    """Several variants (full, thumb, ...) from one decode."""
    image = open_rgb(raw)
    return {name: render(image, shape) for name, shape in shapes.items()}


def content_type(shape: Shape) -> str:
    return "image/jpeg" if shape.format.upper() in ("JPEG", "JPG") else f"image/{shape.format.lower()}"
