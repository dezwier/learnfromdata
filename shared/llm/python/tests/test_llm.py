import base64
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from lfd_llm import LLM, LLMError, SpendLimitReached, Usage, UsageStore, cost_usd
from lfd_llm.client import DEFAULT_MODEL
from lfd_llm.pricing import text_cost
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool


def chat_response(text, prompt=1000, completion=200, cached=0):
    return NS(
        choices=[NS(message=NS(content=text))],
        usage=NS(prompt_tokens=prompt, completion_tokens=completion,
                 prompt_tokens_details=NS(cached_tokens=cached)),
    )


class FakeOpenAI:
    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls = []
        self.chat = NS(completions=NS(create=self._chat))
        self.images = NS(generate=self._image)
        self.audio = NS(transcriptions=NS(create=self._transcribe))
        self.embeddings = NS(create=self._embed)

    def _chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if kwargs.get("stream"):
            return iter([
                NS(choices=[NS(delta=NS(content="Hel"))], usage=None),
                NS(choices=[NS(delta=NS(content="lo"))], usage=None),
                NS(choices=[], usage=NS(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None)),
            ])
        return reply

    def _image(self, **kwargs):
        self.calls.append(kwargs)
        return NS(data=[NS(b64_json=base64.b64encode(b"\x89PNG\r\n\x1a\nimg").decode())], usage=None)

    def _transcribe(self, **kwargs):
        self.calls.append(kwargs)
        return NS(text=" hola ", usage=NS(type="tokens", input_tokens=100, output_tokens=5))

    def _embed(self, **kwargs):
        self.calls.append(kwargs)
        return NS(data=[NS(index=1, embedding=[0.2]), NS(index=0, embedding=[0.1])], usage=NS(prompt_tokens=8))


@pytest.fixture
def store():
    s = UsageStore(create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    s.create()
    return s


def test_prices_count_cached_input_at_the_cached_rate():
    assert text_cost("gpt-5-mini", 1_000_000, 0, 0) == pytest.approx(0.25)
    assert text_cost("gpt-5-mini", 1_000_000, 1_000_000, 0) == pytest.approx(0.025)
    assert text_cost("gpt-5-mini-2025-08-07", 0, 0, 1_000_000) == pytest.approx(2.00)
    # a dated snapshot of gpt-5 is not billed as gpt-5-mini, nor the reverse
    assert text_cost("gpt-5-2025-08-07", 1_000_000, 0, 0) == pytest.approx(1.25)
    # unknown models are expensive on purpose
    assert text_cost("mystery", 1_000_000, 0, 0) > 1


def test_json_parses_bills_and_records(store):
    fake = FakeOpenAI([chat_response('```json\n{"a": 1}\n```', cached=500)])
    llm = LLM(app="test", client=fake, store=store)
    result = llm.json("Give JSON", feature="lemma", user_id=7)
    assert result.value == {"a": 1}
    assert result.usage.cached_tokens == 500
    assert result.usage.cost_usd == pytest.approx(text_cost(DEFAULT_MODEL, 1000, 500, 200))
    call = fake.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert "temperature" not in call  # gpt-5 models take no temperature
    rows = store.daily(1)
    assert rows[0]["feature"] == "lemma" and rows[0]["calls"] == 1
    assert store.tokens(datetime(2000, 1, 1, tzinfo=timezone.utc), user_id=7) == 1200


def test_invalid_json_is_retried_once_then_fails(store):
    fake = FakeOpenAI([chat_response("nope"), chat_response("still nope")])
    llm = LLM(app="test", client=fake, store=store)
    with pytest.raises(LLMError):
        llm.json("x", feature="f")
    assert store.daily(1)[0]["calls"] == 2  # both calls were paid for


def test_json_mode_messages_always_mention_json():
    fake = FakeOpenAI([chat_response('{"a": 1}')])
    LLM(app="t", client=fake).json("Name a colour", system="You are terse.", feature="f")
    messages = fake.calls[0]["messages"]
    assert any("json" in str(m["content"]).lower() for m in messages)
    assert messages[-1]["content"] == "Name a colour"


def test_older_models_get_temperature_and_max_tokens():
    fake = FakeOpenAI([chat_response("hi")])
    LLM(app="t", client=fake).text("hi", feature="f", model="gpt-4o-mini", temperature=0.2,
                                    max_output_tokens=50)
    assert fake.calls[0]["temperature"] == 0.2 and fake.calls[0]["max_tokens"] == 50


def test_vision_sends_images_as_data_urls():
    fake = FakeOpenAI([chat_response('{"caption": "cat"}')])
    LLM(app="t", client=fake).json("Describe", feature="caption", images=[b"\x89PNG\r\n\x1a\n..."])
    parts = fake.calls[0]["messages"][1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_stream_yields_text_and_records_at_the_end(store):
    llm = LLM(app="t", client=FakeOpenAI([None]), store=store)
    assert "".join(llm.stream("hi", feature="chat")) == "Hello"
    assert store.daily(1)[0]["input_tokens"] == 10


def test_image_transcribe_embed(store):
    fake = FakeOpenAI()
    llm = LLM(app="t", client=fake, store=store, image_model="gpt-image-1-mini")
    image = llm.image("a dinosaur", feature="art", quality="low")
    assert image.value.startswith(b"\x89PNG") and image.usage.cost_usd == pytest.approx(0.005)
    assert llm.transcribe(b"...", feature="stt").value == "hola"
    assert llm.embed(["a", "b"], feature="rag").value == [[0.1], [0.2]]
    assert {r["feature"] for r in store.daily(1)} == {"art", "stt", "rag"}


def test_daily_cap_stops_before_calling(store):
    store.record(Usage(feature="x", model="gpt-5-mini", cost_usd=2.995))
    fake = FakeOpenAI([chat_response("hi")])
    llm = LLM(app="t", client=fake, store=store, daily_limit_usd=3.0)
    with pytest.raises(SpendLimitReached):
        llm.text("hi", feature="f")
    assert fake.calls == []
    # yesterday's spend does not count
    store2 = UsageStore(create_engine("sqlite://"))
    store2.create()
    store2.record(Usage(feature="x", model="m", cost_usd=99), at=datetime.now(timezone.utc) - timedelta(days=1))
    LLM(app="t", client=FakeOpenAI([chat_response("ok")]), store=store2, daily_limit_usd=3.0).text("hi", feature="f")


def test_user_cap_stops_that_user_only(store):
    from lfd_llm import UserLimitReached

    store.record(Usage(feature="x", model="gpt-5-mini", user_id="7", cost_usd=0.999))
    fake = FakeOpenAI([chat_response("hi"), chat_response("hi")])
    llm = LLM(app="t", client=fake, store=store, user_daily_limit_usd=1.0)
    with pytest.raises(UserLimitReached) as caught:
        llm.text("hi", feature="f", user_id=7)
    assert 0 < caught.value.retry_after <= 86400 and fake.calls == []
    llm.text("hi", feature="f", user_id=8)  # someone else
    llm.text("hi", feature="f")  # no user: only the app's cap applies
    allowance = llm.allowance(7)
    assert allowance.limit_usd == 1.0 and allowance.remaining_usd == pytest.approx(0.001)
    llm.check(user_id=7)  # a cent left: a check with no reserve passes
    store.record(Usage(feature="x", model="m", user_id="7", cost_usd=0.001))
    with pytest.raises(UserLimitReached):
        llm.check(user_id=7)  # before work that does not go through LLM


def test_user_limit_callable_sets_tiers(store):
    store.record(Usage(feature="x", model="m", user_id="premium", cost_usd=2.0))
    llm = LLM(app="t", client=FakeOpenAI([chat_response("hi")]), store=store, user_daily_limit_usd=1.0,
              user_limit=lambda uid: 5.0 if uid == "premium" else 1.0)
    llm.text("hi", feature="f", user_id="premium")
    assert llm.allowance("nobody").limit_usd == 1.0


def test_limit_response_is_a_429(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lfd_llm.router import add_limit_handler

    store.record(Usage(feature="x", model="m", user_id="7", cost_usd=5))
    llm = LLM(app="t", client=FakeOpenAI([]), store=store, user_daily_limit_usd=1.0)
    app = FastAPI()
    add_limit_handler(app)

    @app.get("/ask")
    def ask():
        llm.check(user_id=7)

    response = TestClient(app).get("/ask")
    assert response.status_code == 429 and response.json()["code"] == "ai_user_limit"
    assert int(response.headers["Retry-After"]) == response.json()["retry_after"]


def test_no_key_is_unavailable():
    from lfd_llm import LLMUnavailable

    with pytest.raises(LLMUnavailable):
        LLM(app="t").text("hi", feature="f")


def test_usage_router(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lfd_llm.router import usage_router

    store.record(cost_usd_usage := Usage(feature="f", model="gpt-5-mini", input_tokens=10))
    cost_usd(cost_usd_usage)
    app = FastAPI()
    app.include_router(usage_router(store, app="talivo", key="secret"), prefix="/api/v1")
    client = TestClient(app)
    assert client.get("/api/v1/internal/llm-usage").status_code == 403
    body = client.get("/api/v1/internal/llm-usage", headers={"X-Usage-Key": "secret"}).json()
    assert body["app"] == "talivo" and body["rows"][0]["calls"] == 1
    closed = FastAPI()
    closed.include_router(usage_router(store, app="x", key=""))
    assert TestClient(closed).get("/internal/llm-usage").status_code == 404


def test_forget_user_keeps_cost(store):
    store.record(Usage(feature="f", model="m", user_id="7", cost_usd=1.0))
    store.forget_user(7)
    since = datetime(2000, 1, 1, tzinfo=timezone.utc)
    assert store.tokens(since, user_id=7) == 0
    assert store.spent_usd(since) == 1.0


def test_generation_model_short_context_rates():
    from lfd_llm.pricing import text_cost

    for name, price in (("gpt-6-luna", .61), ("gpt-6.1-terra", 6.05), ("gpt-6.2-sol", 12.1), ("gpt-6.3-astra", 48.4)):
        assert text_cost(name, 2_000, 1_000, 1_000) == pytest.approx(price / 1000)
