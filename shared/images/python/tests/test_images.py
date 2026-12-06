import io

import pytest
from lfd_llm import LLMError, LLMUnavailable, Result, Usage
from PIL import Image

from lfd_images import FAKE_PNG, Shape, generate_image, render, render_all, short_error


def _png(width=600, height=600, color="green") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _size(data: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(data)).size


class _LLM:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def image(self, prompt, *, feature, user_id=None):
        self.calls.append((prompt, feature, user_id))
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return Result(outcome, Usage(feature=feature, model="gpt-image", images=1, cost_usd=0.04))


def test_portrait_crop_and_cap():
    data = render(_png(1024, 1024), Shape(aspect=(3, 4), max_width=768, max_height=1024))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = _size(data)
    assert width * 4 == height * 3 and height <= 1024


def test_never_upscales():
    assert _size(render(_png(100, 100), Shape(max_width=512, max_height=512))) == (100, 100)


def test_variants_from_one_decode():
    out = render_all(_png(1024, 1536), {
        "full": Shape(aspect=(1, 1), max_width=1024, max_height=1024),
        "thumb": Shape(aspect=(1, 1), max_width=512, max_height=512, format="JPEG", quality=82),
    })
    assert _size(out["full"]) == (1024, 1024)
    assert _size(out["thumb"]) == (512, 512) and out["thumb"][:2] == b"\xff\xd8"


def test_generate_shapes_and_keeps_usage():
    llm = _LLM(_png(1024, 1536))
    image = generate_image(llm, "a fern", feature="tool_image", shape=Shape(aspect=(1, 1)), user_id="u1")
    assert _size(image.data) == (1024, 1024)
    assert image.usage.cost_usd == 0.04
    assert llm.calls == [("a fern", "tool_image", "u1")]


def test_unavailable_is_not_retried():
    llm, pauses = _LLM(LLMUnavailable("no credit")), []
    with pytest.raises(LLMUnavailable):
        generate_image(llm, "x", feature="f", attempts=3, sleep=pauses.append)
    assert len(llm.calls) == 1 and pauses == []


def test_errors_are_retried_then_raised():
    llm, pauses, beats = _LLM(LLMError("503 Service Unavailable")), [], []
    with pytest.raises(LLMError):
        generate_image(llm, "x", feature="f", attempts=3, backoff_seconds=2, sleep=pauses.append,
                       heartbeat=lambda: beats.append(1))
    assert len(llm.calls) == 3 and pauses == [2, 4] and len(beats) == 3


def test_a_retry_can_succeed():
    llm = _LLM(LLMError("timeout"), b"not an image", FAKE_PNG)
    image = generate_image(llm, "x", feature="f", attempts=3, shape=Shape(), sleep=lambda _: None)
    assert _size(image.data) == (1, 1) and len(llm.calls) == 3


def test_short_error():
    assert short_error("OpenAI API error: 503 Service Unavailable") == "service unavailable"
    assert short_error("You exceeded your current quota") == "quota exceeded"
    assert len(short_error("x" * 300)) == 120
