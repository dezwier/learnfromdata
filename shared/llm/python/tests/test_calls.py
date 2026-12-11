"""How calls fail and what they record: OpenAI errors as LLMError/LLMUnavailable, the JSON retry,
the reasoning_effort fallback, streams, usage rows that never break a call, pricing edges,
from_env, and the usage endpoint's key and bounds. OpenAI is a fake; nothing goes on the network."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import openai
import pytest
from lfd_llm import LLM, LLMError, LLMUnavailable, Usage, UsageStore, UserLimitReached
from lfd_llm.client import DEFAULT_MODEL, parse_json
from lfd_llm.pricing import UNKNOWN_IMAGE, audio_cost, cost_usd, image_cost, text_cost
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

try:  # the OpenAI SDK's own copy of httpx, when it has one
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def api_error(cls, status, message="nope"):
    return cls(message, response=httpx.Response(status, request=REQUEST), body=None)


def chat_response(text, prompt=1000, completion=200):
    return NS(
        choices=[NS(message=NS(content=text))],
        usage=NS(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=None),
    )


class FakeOpenAI:
    """Replies in order; an exception in the list is raised instead."""

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls = []
        self.chat = NS(completions=NS(create=self._next))
        self.images = NS(generate=self._next)
        self.audio = NS(transcriptions=NS(create=self._next))
        self.embeddings = NS(create=self._next)

    def _next(self, **kwargs):
        self.calls.append(dict(kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture
def store():
    s = UsageStore(create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    s.create()
    return s


SINCE = datetime(2000, 1, 1, tzinfo=timezone.utc)

# --- errors -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error, expected",
    [
        (api_error(openai.AuthenticationError, 401), LLMUnavailable),
        (api_error(openai.PermissionDeniedError, 403), LLMUnavailable),
        (api_error(openai.RateLimitError, 429, "insufficient_quota"), LLMUnavailable),
        (api_error(openai.BadRequestError, 400), LLMError),
        (api_error(openai.InternalServerError, 500), LLMError),
        (openai.APIConnectionError(request=REQUEST), LLMError),
    ],
)
def test_openai_errors_are_translated(store, error, expected):
    fake = FakeOpenAI([error])
    with pytest.raises(expected) as caught:
        LLM(app="t", client=fake, store=store).text("hi", feature="f")
    assert caught.value.__cause__ is error
    if expected is LLMError:
        assert not isinstance(caught.value, LLMUnavailable)  # a plain failure, the caller may retry
    assert store.daily(1) == []  # nothing was billed


@pytest.mark.parametrize("call", ["image", "transcribe", "embed"])
def test_other_calls_translate_errors_too(call):
    fake = FakeOpenAI([api_error(openai.AuthenticationError, 401)])
    llm = LLM(app="t", client=fake)
    with pytest.raises(LLMUnavailable):
        {"image": lambda: llm.image("x", feature="f"),
         "transcribe": lambda: llm.transcribe(b"x", feature="f"),
         "embed": lambda: llm.embed(["x"], feature="f")}[call]()


def test_non_openai_errors_pass_through():
    fake = FakeOpenAI([KeyError("bug")])
    with pytest.raises(KeyError):
        LLM(app="t", client=fake).text("hi", feature="f")


def test_no_key_never_builds_a_client(monkeypatch):
    llm = LLM(app="t", api_key=None)
    assert not llm.configured
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        llm.client


def test_key_makes_it_configured_without_a_call():
    assert LLM(app="t", api_key="sk-test").configured


# --- reasoning_effort fallback ------------------------------------------------------------------


def test_rejected_reasoning_effort_is_dropped_and_retried_once(store):
    fake = FakeOpenAI([
        api_error(openai.BadRequestError, 400, "Unsupported parameter: 'reasoning_effort'"),
        chat_response("ok"),
    ])
    result = LLM(app="t", client=fake, store=store).text("hi", feature="f", reasoning="low")
    assert result.value == "ok"
    assert fake.calls[0]["reasoning_effort"] == "low" and "reasoning_effort" not in fake.calls[1]
    assert store.daily(1)[0]["calls"] == 1


def test_other_bad_requests_are_not_retried():
    fake = FakeOpenAI([api_error(openai.BadRequestError, 400, "messages too long"), chat_response("ok")])
    with pytest.raises(LLMError):
        LLM(app="t", client=fake).text("hi", feature="f", reasoning="low")
    assert len(fake.calls) == 1


def test_bad_request_without_reasoning_effort_is_not_retried():
    fake = FakeOpenAI([api_error(openai.BadRequestError, 400, "reasoning is off"), chat_response("ok")])
    with pytest.raises(LLMError):
        LLM(app="t", client=fake).text("hi", feature="f")
    assert len(fake.calls) == 1


def test_fallback_failure_is_translated():
    fake = FakeOpenAI([
        api_error(openai.BadRequestError, 400, "reasoning_effort not supported"),
        api_error(openai.RateLimitError, 429),
    ])
    with pytest.raises(LLMUnavailable):
        LLM(app="t", client=fake).text("hi", feature="f", reasoning="low")


def test_reasoning_models_get_no_temperature_and_max_completion_tokens():
    fake = FakeOpenAI([chat_response("ok")])
    LLM(app="t", client=fake).text("hi", feature="f", model="o3-mini", temperature=0.5, max_output_tokens=10,
                                   reasoning="high")
    call = fake.calls[0]
    assert "temperature" not in call and "max_tokens" not in call
    assert call["max_completion_tokens"] == 10 and call["reasoning_effort"] == "high"


def test_gpt6_models_are_reasoning_models():
    fake = FakeOpenAI([chat_response("ok")])
    LLM(app="t", client=fake).text("hi", feature="f", model="gpt-6.1-terra", max_output_tokens=50,
                                    temperature=0.2)
    assert fake.calls[0]["max_completion_tokens"] == 50
    assert "temperature" not in fake.calls[0] and "max_tokens" not in fake.calls[0]


def test_older_models_get_no_reasoning_effort():
    fake = FakeOpenAI([chat_response("ok")])
    LLM(app="t", client=fake).text("hi", feature="f", model="gpt-4.1", reasoning="high")
    assert "reasoning_effort" not in fake.calls[0]


# --- JSON ---------------------------------------------------------------------------------------


def test_invalid_then_valid_json_bills_both_attempts(store):
    fake = FakeOpenAI([chat_response("not json", 100, 10), chat_response('{"ok": true}', 100, 10)])
    result = LLM(app="t", client=fake, store=store).json("x", feature="f", user_id=3)
    assert result.value == {"ok": True}
    assert result.usage.input_tokens == 200 and result.usage.output_tokens == 20
    assert result.usage.cost_usd == pytest.approx(2 * text_cost(DEFAULT_MODEL, 100, 0, 10))
    assert store.daily(1)[0]["calls"] == 2
    assert store.tokens(SINCE, user_id=3) == 220


@pytest.mark.parametrize("attempts, calls", [(1, 1), (3, 3), (0, 1)])
def test_json_attempts(attempts, calls):
    fake = FakeOpenAI([chat_response("bad")] * 3)
    with pytest.raises(LLMError, match="No valid JSON"):
        LLM(app="t", client=fake).json("x", feature="f", attempts=attempts)
    assert len(fake.calls) == calls


def test_json_retry_stops_at_the_user_cap(store):
    # The first answer was invalid and used up the allowance: the retry is refused, not sent.
    fake = FakeOpenAI([chat_response("bad", 1_000_000, 0), chat_response('{"a": 1}')])
    llm = LLM(app="t", client=fake, store=store, user_daily_limit_usd=0.255)
    with pytest.raises(UserLimitReached):
        llm.json("x", feature="f", user_id=1)
    assert len(fake.calls) == 1


def test_empty_reply_is_invalid_json():
    fake = FakeOpenAI([NS(choices=[], usage=None), NS(choices=[NS(message=None)], usage=None)])
    with pytest.raises(LLMError):
        LLM(app="t", client=fake).json("x", feature="f")


@pytest.mark.parametrize(
    "text, value",
    [('{"a": 1}', {"a": 1}), ('```json\n[1, 2]\n```', [1, 2]), ("```\n{}\n```", {}), ('  "s"  ', "s")],
)
def test_parse_json(text, value):
    assert parse_json(text) == value


@pytest.mark.parametrize("text", ["", None, "```json\n{\n```", "Sure! {\"a\": 1}"])
def test_parse_json_refuses(text):
    with pytest.raises(ValueError):
        parse_json(text)


def test_json_from_messages_keeps_the_callers_list():
    messages = [{"role": "user", "content": "Name a colour"}]
    fake = FakeOpenAI([chat_response('{"c": "red"}')])
    LLM(app="t", client=fake).json(messages, feature="f")
    assert messages == [{"role": "user", "content": "Name a colour"}]
    assert "json" in fake.calls[0]["messages"][0]["content"].lower()


# --- streams ------------------------------------------------------------------------------------


def chunks(*parts, usage=None, error=None):
    for p in parts:
        yield NS(choices=[NS(delta=NS(content=p))], usage=None)
    if error is not None:
        raise error
    if usage is not None:
        yield NS(choices=[], usage=usage)


def test_stream_failure_midway_is_translated_and_not_billed(store):
    fake = FakeOpenAI([chunks("He", error=api_error(openai.InternalServerError, 500))])
    out = []
    with pytest.raises(LLMError):
        for delta in LLM(app="t", client=fake, store=store).stream("hi", feature="chat"):
            out.append(delta)
    assert out == ["He"] and store.daily(1) == []


def test_stream_records_for_the_user(store):
    usage = NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)
    fake = FakeOpenAI([chunks("a", "", None, "b", usage=usage)])
    llm = LLM(app="t", client=fake, store=store)
    assert list(llm.stream("hi", feature="chat", user_id=9)) == ["a", "b"]
    assert store.tokens(SINCE, user_id=9) == 15
    assert fake.calls[0]["stream_options"] == {"include_usage": True}


def test_stream_that_is_never_read_does_not_call_openai():
    fake = FakeOpenAI([])
    LLM(app="t", client=fake).stream("hi", feature="chat")  # a generator: nothing happens yet
    assert fake.calls == []


# --- recording ----------------------------------------------------------------------------------


def test_lost_usage_row_never_fails_the_call():
    broken = UsageStore(create_engine("sqlite://"))  # table never created: every insert fails
    fake = FakeOpenAI([chat_response("ok")])
    assert LLM(app="t", client=fake, store=broken).text("hi", feature="f").value == "ok"


def test_record_truncates_long_feature_and_model(store):
    store.record(Usage(feature="f" * 100, model="m" * 100, cost_usd=0.5))
    row = store.daily(1)[0]
    assert row["feature"] == "f" * 64 and row["model"] == "m" * 64


def test_preset_cost_is_kept(store):
    llm = LLM(app="t", client=FakeOpenAI(), store=store)
    usage = llm._record(Usage(feature="f", model="gpt-5-mini", input_tokens=1_000_000, cost_usd=0.01))
    assert usage.cost_usd == 0.01


def test_daily_groups_by_day_feature_model(store):
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    store.record(Usage(feature="a", model="m", input_tokens=1, cost_usd=0.1), at=now)
    store.record(Usage(feature="a", model="m", input_tokens=2, cost_usd=0.2), at=now)
    store.record(Usage(feature="b", model="m", cost_usd=0.3), at=now - timedelta(days=1))
    store.record(Usage(feature="old", model="m", cost_usd=9), at=now - timedelta(days=2))
    rows = store.daily(2, now=now)
    assert [(r["day"], r["feature"], r["calls"]) for r in rows] == [("2026-12-07", "b", 1), ("2026-12-08", "a", 2)]
    assert rows[1]["input_tokens"] == 3 and rows[1]["cost_usd"] == pytest.approx(0.3)


def test_daily_zero_days_is_today(store):
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    store.record(Usage(feature="y", model="m"), at=now - timedelta(days=1))
    store.record(Usage(feature="t", model="m"), at=now)
    assert [r["feature"] for r in store.daily(0, now=now)] == ["t"]


def test_forget_user_leaves_others(store):
    store.record(Usage(feature="f", model="m", user_id="7", input_tokens=5))
    store.record(Usage(feature="f", model="m", user_id="8", input_tokens=6))
    store.forget_user("7")
    assert store.tokens(SINCE, user_id=8) == 6 and store.tokens(SINCE, user_id=7) == 0


# --- pricing edges ------------------------------------------------------------------------------


def test_cached_tokens_beyond_input_are_capped():
    assert text_cost("gpt-5-mini", 100, 500, 0) == pytest.approx(text_cost("gpt-5-mini", 100, 100, 0))


def test_negative_counts_cost_nothing():
    assert text_cost("gpt-5-mini", -5, -5, -5) == 0


def test_model_names_are_case_and_space_insensitive():
    assert text_cost(" GPT-5-Mini ", 1_000_000, 0, 0) == pytest.approx(0.25)


def test_dated_snapshot_uses_the_base_price():
    assert text_cost("gpt-4o-mini-2024-07-18", 1_000_000, 0, 0) == pytest.approx(0.15)


def test_missing_model_with_a_known_prefix_is_billed_high():
    rate_in, _, rate_out = (2.50, 2.50, 15.00)  # UNKNOWN_TEXT
    assert text_cost("gpt-5-pro", 1_000_000, 0, 1_000_000) >= rate_in + rate_out
    assert text_cost("gpt-5-mini-preview", 1_000_000, 0, 0) >= rate_in


def test_short_dated_snapshot_uses_the_base_price():
    assert text_cost("gpt-5-mini-0807", 1_000_000, 0, 0) == pytest.approx(0.25)


def test_image_prices():
    assert image_cost("gpt-image-2.5-flare", quality="HIGH") == pytest.approx(0.12)
    assert image_cost("gpt-image-2.5-flare", quality=None) == pytest.approx(0.07)  # medium
    assert image_cost("gpt-image-2.5-flare", quality="ultra") == pytest.approx(0.07)  # unknown quality: medium
    assert image_cost("mystery-image", quality="low") == UNKNOWN_IMAGE
    assert image_cost("gpt-image-1", quality="low", images=0) == pytest.approx(0.011)  # at least one
    assert image_cost("gpt-image-1", text_in=1_000_000) == pytest.approx(5.00)  # tokens win when reported


def test_audio_prices():
    assert audio_cost("whisper-1", 60) == pytest.approx(0.006)
    assert audio_cost("whisper-1", -10) == 0
    usage = Usage(feature="f", model="whisper-1", audio_seconds=120)
    assert cost_usd(usage) == pytest.approx(0.012)
    tokens = Usage(feature="f", model="gpt-4o-mini-transcribe", audio_seconds=120, input_tokens=1_000_000)
    assert cost_usd(tokens) == pytest.approx(1.25)  # tokens bill, not minutes


def test_transcribe_bills_seconds_when_no_tokens(store):
    fake = FakeOpenAI(["  plain text  "])
    result = LLM(app="t", client=fake, store=store).transcribe(b"x", feature="stt", model="whisper-1", seconds=30)
    assert result.value == "plain text"
    assert result.usage.audio_seconds == 30 and result.usage.cost_usd == pytest.approx(0.003)


# --- from_env -----------------------------------------------------------------------------------


@pytest.fixture
def env(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "LLM_DAILY_LIMIT_USD", "LLM_USER_DAILY_LIMIT_USD"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_from_env_reads_caps(env):
    env.setenv("OPENAI_API_KEY", " sk-test ")
    env.setenv("LLM_DAILY_LIMIT_USD", "5")
    env.setenv("LLM_USER_DAILY_LIMIT_USD", " 0.25 ")
    llm = LLM.from_env("talivo")
    assert llm.daily_limit_usd == 5.0 and llm.user_daily_limit_usd == 0.25 and llm._api_key == "sk-test"


def test_from_env_blank_means_no_cap_and_defaults(env):
    env.setenv("LLM_DAILY_LIMIT_USD", "  ")
    env.setenv("OPENAI_MODEL", "")
    llm = LLM.from_env("talivo")
    assert llm.daily_limit_usd is None and llm.user_daily_limit_usd is None
    assert llm.model == DEFAULT_MODEL == "gpt-6.1-terra" and not llm.configured


def test_from_env_overrides_win(env):
    env.setenv("LLM_DAILY_LIMIT_USD", "5")
    assert LLM.from_env("t", daily_limit_usd=1.0).daily_limit_usd == 1.0


def test_from_env_refuses_a_cap_that_is_not_a_number(env):
    env.setenv("LLM_DAILY_LIMIT_USD", "five")
    with pytest.raises(ValueError):
        LLM.from_env("t")


# --- the usage endpoint -------------------------------------------------------------------------


@pytest.fixture
def usage_api(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lfd_llm.router import usage_router

    monkeypatch.delenv("LFD_USAGE_KEY", raising=False)
    app = FastAPI()
    app.include_router(usage_router(store, app="talivo"))
    return TestClient(app), monkeypatch


def test_usage_endpoint_key_from_env(usage_api):
    client, env = usage_api
    assert client.get("/internal/llm-usage").status_code == 404  # no key set: nothing exposed
    env.setenv("LFD_USAGE_KEY", "k")
    assert client.get("/internal/llm-usage").status_code == 403
    assert client.get("/internal/llm-usage", headers={"X-Usage-Key": "K"}).status_code == 403
    assert client.get("/internal/llm-usage", headers={"X-Usage-Key": "k "}).status_code == 403
    assert client.get("/internal/llm-usage", headers={"X-Usage-Key": "k"}).status_code == 200


def test_usage_endpoint_days_bounds(usage_api):
    client, env = usage_api
    env.setenv("LFD_USAGE_KEY", "k")
    key = {"X-Usage-Key": "k"}
    assert client.get("/internal/llm-usage?days=1", headers=key).json()["days"] == 1
    assert client.get("/internal/llm-usage?days=400", headers=key).status_code == 200
    assert client.get("/internal/llm-usage?days=0", headers=key).status_code == 422
    assert client.get("/internal/llm-usage?days=401", headers=key).status_code == 422


def test_usage_endpoint_not_in_openapi(usage_api):
    client, _ = usage_api
    assert "/internal/llm-usage" not in client.app.openapi()["paths"]
