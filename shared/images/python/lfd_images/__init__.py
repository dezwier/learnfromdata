"""AI image generation for the Learn from Data apps (see ../SPEC.md).

Built on lfd-llm (the call, its cost and limits) and used with lfd-media (where the bytes go).
Prompts stay in each app.
"""
from __future__ import annotations

from .generate import FAKE_PNG, GeneratedImage, generate_image, short_error
from .shape import Shape, content_type, crop_to_aspect, fit, open_rgb, render, render_all

__all__ = [
    "FAKE_PNG", "GeneratedImage", "Shape", "content_type", "crop_to_aspect", "fit", "generate_image",
    "open_rgb", "render", "render_all", "short_error",
]
