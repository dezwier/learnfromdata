"""What one call costs, in USD, from OpenAI's published prices (estimates).

Text models bill per 1M tokens: input, cached input, output (reasoning tokens count as
output). Image models bill per token where the API reports tokens, else a flat price per
image. Speech-to-text bills audio tokens, or minutes for older models. A model missing here
is billed at a deliberately high rate, so a new model cannot go unnoticed as free.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# USD per 1M tokens: (input, cached input, output)
TEXT: dict[str, tuple[float, float, float]] = {
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5": (1.25, 0.125, 10.00),
    "gpt-5.1": (1.25, 0.125, 10.00),
    "gpt-5.2": (1.75, 0.175, 14.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5-nano": (0.05, 0.005, 0.40),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    # speech-to-text, per token (audio in, -, text out)
    "gpt-4o-transcribe": (2.50, 2.50, 10.00),
    "gpt-4o-mini-transcribe": (1.25, 1.25, 5.00),
    # embeddings (input only)
    "text-embedding-3-small": (0.02, 0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.13, 0.0),
}
UNKNOWN_TEXT = (2.50, 2.50, 15.00)

# Image models priced per token: (text in, image in, image out) per 1M tokens
IMAGE_TOKENS: dict[str, tuple[float, float, float]] = {
    "gpt-image-1": (5.00, 10.00, 40.00),
    "gpt-image-1-mini": (2.00, 2.50, 8.00),
}
# Flat USD per image by quality, when the API reports no tokens
IMAGE_FLAT: dict[str, dict[str, float]] = {
    "gpt-image-2.5-flare": {"low": 0.04, "medium": 0.07, "high": 0.12},
    "gpt-image-2.5-sunburst": {"low": 0.05, "medium": 0.10, "high": 0.16},
    "gpt-image-1.5": {"low": 0.02, "medium": 0.05, "high": 0.20},
    "gpt-image-1": {"low": 0.011, "medium": 0.042, "high": 0.167},
    "gpt-image-1-mini": {"low": 0.005, "medium": 0.011, "high": 0.036},
    "dall-e-3": {"low": 0.04, "medium": 0.04, "high": 0.08},
}
UNKNOWN_IMAGE = 0.20

# USD per minute of audio, for models that report duration instead of tokens
AUDIO_MINUTE: dict[str, float] = {"whisper-1": 0.006}


_SNAPSHOT = re.compile(r"\d{4}(-\d{2}-\d{2})?")


def _lookup(table: dict, model: str):
    key = (model or "").strip().lower()
    if key in table:
        return table[key]
    # dated snapshots (gpt-5-mini-2025-08-07, gpt-4-0613) cost what their model costs; any other
    # suffix is another model (gpt-5-pro is not gpt-5) and gets the unknown price
    for name in sorted(table, key=len, reverse=True):
        if key.startswith(name + "-") and _SNAPSHOT.fullmatch(key[len(name) + 1:]):
            return table[name]
    return None


@dataclass
class Usage:
    """One call: what it used and what it cost."""

    feature: str
    model: str
    user_id: str | None = None
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    images: int = 0
    audio_seconds: float = 0.0
    cost_usd: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def text_cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    rate_in, rate_cached, rate_out = _lookup(TEXT, model) or UNKNOWN_TEXT
    cached = min(max(0, cached_tokens), max(0, input_tokens))
    fresh = max(0, input_tokens) - cached
    return (fresh * rate_in + cached * rate_cached + max(0, output_tokens) * rate_out) / 1_000_000


def image_cost(model: str, *, quality: str | None = None, text_in: int = 0, image_in: int = 0,
               image_out: int = 0, images: int = 1) -> float:
    rates = _lookup(IMAGE_TOKENS, model)
    if rates and (text_in or image_in or image_out):
        return (text_in * rates[0] + image_in * rates[1] + image_out * rates[2]) / 1_000_000
    flat = _lookup(IMAGE_FLAT, model)
    per_image = flat.get((quality or "medium").lower(), flat.get("medium")) if flat else UNKNOWN_IMAGE
    if per_image is None:
        per_image = UNKNOWN_IMAGE
    return per_image * max(1, images)


def audio_cost(model: str, seconds: float) -> float:
    per_minute = _lookup(AUDIO_MINUTE, model)
    return (per_minute if per_minute is not None else 0.006) * max(0.0, seconds) / 60


def cost_usd(usage: Usage, *, quality: str | None = None) -> float:
    """Fill in and return usage.cost_usd from its counts."""
    if usage.images:
        usage.cost_usd = image_cost(
            usage.model,
            quality=quality,
            text_in=int(usage.extra.get("text_in", 0)),
            image_in=int(usage.extra.get("image_in", 0)),
            image_out=usage.output_tokens,
            images=usage.images,
        )
    elif usage.audio_seconds and not usage.tokens:
        usage.cost_usd = audio_cost(usage.model, usage.audio_seconds)
    else:
        usage.cost_usd = text_cost(usage.model, usage.input_tokens, usage.cached_tokens, usage.output_tokens)
    return usage.cost_usd


def reserve_usd(model: str, max_output_tokens: int) -> float:
    """Worst case for one text call, to check a spend cap before calling."""
    return text_cost(model, 4_000, 0, max_output_tokens)
