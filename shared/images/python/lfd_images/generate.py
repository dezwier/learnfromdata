"""One generated image through lfd-llm, retried when retrying can help."""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Callable

from lfd_llm import LLMUnavailable

from .shape import Shape, render

# 1×1 PNG for fakes in tests.
FAKE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes  # shaped when a shape was given, else as the model returned it
    usage: Any  # lfd_llm.Usage (model, images, cost_usd, ...)


def generate_image(
    llm: Any,
    prompt: str,
    *,
    feature: str,
    shape: Shape | None = None,
    user_id: Any = None,
    attempts: int = 1,
    backoff_seconds: float = 1.0,
    heartbeat: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> GeneratedImage:
    """Generate with `llm.image` (an lfd_llm.LLM) and shape the result.

    LLMUnavailable (no key, no credit, rate or spend limit) is raised at once: retrying will not
    help. Other failures, including an image that will not decode, are retried `attempts` times
    with a growing pause; the last one is raised. `heartbeat` runs before each attempt (renew a
    job lease, for instance).
    """
    last: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        if heartbeat is not None:
            heartbeat()
        try:
            kwargs = {"feature": feature} if user_id is None else {"feature": feature, "user_id": user_id}
            result = llm.image(prompt, **kwargs)
            data = render(result.value, shape) if shape is not None else result.value
            return GeneratedImage(data, result.usage)
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            last = exc
            if attempt < attempts:
                sleep(backoff_seconds * attempt)
    assert last is not None
    raise last


_SHORT = (
    (("quota exceeded", "exceeded your current quota"), "quota exceeded"),
    (("503", "service unavailable"), "service unavailable"),
    (("out of capacity",), "out of capacity"),
    (("deadline expired",), "deadline expired"),
    (("no longer available",), "model unavailable for this API key"),
    (("timeout", "timed out"), "timeout"),
)


def short_error(message: str) -> str:
    """One line for logs and batch summaries."""
    text = str(message).strip()
    for prefix in ("Failed to generate image: ", "OpenAI API error: ", "OpenAI API request failed: "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    lower = text.lower()
    for needles, short in _SHORT:
        if any(needle in lower for needle in needles):
            return short
    return text if len(text) <= 120 else text[:117] + "..."
