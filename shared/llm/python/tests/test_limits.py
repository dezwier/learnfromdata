"""Daily spend caps (SPEC.md, Spend caps): exactly at and just over the app's and a user's cap,
the UTC day boundary, the reserve a call checks with, tiers, allowance, and the 429 shape."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from lfd_llm import (
    LLM,
    LimitReached,
    LLMUnavailable,
    SpendLimitReached,
    Usage,
    UsageStore,
    UserLimitReached,
)
from lfd_llm.pricing import image_cost, reserve_usd
from lfd_llm.usage import day_start
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool


def chat_response(text="hi", prompt=10, completion=2):
    return NS(
        choices=[NS(message=NS(content=text))],
        usage=NS(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=None),
    )


class FakeOpenAI:
    """Answers every call; counts them so a refused call can be shown never to reach OpenAI."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self._chat))
        self.images = NS(generate=self._image)
        self.audio = NS(transcriptions=NS(create=self._transcribe))
        self.embeddings = NS(create=self._embed)

    def _chat(self, **kwargs):
        self.calls.append(("chat", kwargs))
        if kwargs.get("stream"):
            return iter([NS(choices=[NS(delta=NS(content="hi"))], usage=None)])
        return chat_response('{"a": 1}')

    def _image(self, **kwargs):
        self.calls.append(("image", kwargs))
        return NS(data=[NS(b64_json="aW1n")], usage=None)

    def _transcribe(self, **kwargs):
        self.calls.append(("audio", kwargs))
        return NS(text="hi", usage=None)

    def _embed(self, **kwargs):
        self.calls.append(("embed", kwargs))
        return NS(data=[NS(index=0, embedding=[0.1])], usage=NS(prompt_tokens=1))


@pytest.fixture
def store():
    s = UsageStore(create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
    s.create()
    return s


def spend(store, usd, user_id=None, at=None):
    store.record(Usage(feature="x", model="gpt-5-mini", user_id=user_id, cost_usd=usd), at=at)


# --- the app's cap ------------------------------------------------------------------------------


def test_app_cap_exactly_reached_refuses(store):
    spend(store, 3.0)
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=3.0)
    with pytest.raises(SpendLimitReached):
        llm.check()


def test_app_cap_just_under_passes_a_check_without_reserve(store):
    spend(store, 2.99)
    LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=3.0).check()


def test_app_cap_counts_the_reserve(store):
    spend(store, 2.0)
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=3.0)
    llm.check(reserve=0.99)
    with pytest.raises(SpendLimitReached):
        llm.check(reserve=1.0)  # would land exactly on the cap


def test_app_cap_stops_every_user(store):
    spend(store, 5.0, user_id="someone")
    fake = FakeOpenAI()
    llm = LLM(app="t", client=fake, store=store, daily_limit_usd=5.0, user_daily_limit_usd=100.0)
    for user in (None, "someone", "other"):
        with pytest.raises(SpendLimitReached):
            llm.text("hi", feature="f", user_id=user)
    assert fake.calls == []


def test_app_cap_wins_over_the_user_cap(store):
    spend(store, 5.0, user_id="7")
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=5.0, user_daily_limit_usd=5.0)
    with pytest.raises(SpendLimitReached):
        llm.check(user_id=7)


def test_zero_cap_refuses_everything(store):
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=0.0)
    with pytest.raises(SpendLimitReached):
        llm.check()


def test_text_call_checks_its_worst_case_before_calling(store):
    reserve = reserve_usd("gpt-5-mini", 4_000)
    fake = FakeOpenAI()
    spend(store, 1.0 - reserve + 0.0001)
    llm = LLM(app="t", client=fake, store=store, daily_limit_usd=1.0)
    with pytest.raises(SpendLimitReached):
        llm.text("hi", feature="f")
    assert fake.calls == []


def test_smaller_max_output_tokens_means_a_smaller_reserve(store):
    fake = FakeOpenAI()
    spend(store, 1.0 - reserve_usd("gpt-5-mini", 4_000) + 0.0001)
    llm = LLM(app="t", client=fake, store=store, daily_limit_usd=1.0)
    llm.text("hi", feature="f", max_output_tokens=100)
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda llm: llm.json("x", feature="f"),
        lambda llm: list(llm.stream("x", feature="f")),
        lambda llm: llm.image("x", feature="f"),
        lambda llm: llm.transcribe(b"x", feature="f"),
        lambda llm: llm.embed(["x"], feature="f"),
    ],
    ids=["json", "stream", "image", "transcribe", "embed"],
)
def test_every_kind_of_call_checks_the_cap(store, call):
    spend(store, 10.0)
    fake = FakeOpenAI()
    with pytest.raises(SpendLimitReached):
        call(LLM(app="t", client=fake, store=store, daily_limit_usd=10.0))
    assert fake.calls == []


@pytest.mark.parametrize("margin, refused", [(0.0001, True), (-0.0001, False)])
def test_image_reserve_is_the_image_price(store, margin, refused):
    price = image_cost("gpt-image-2.5-flare", quality="low")
    spend(store, 1.0 - price + margin)
    fake = FakeOpenAI()
    llm = LLM(app="t", client=fake, store=store, daily_limit_usd=1.0)
    if refused:
        with pytest.raises(SpendLimitReached):
            llm.image("x", feature="f")
    else:
        llm.image("x", feature="f")
    assert len(fake.calls) == (0 if refused else 1)


def test_no_store_means_no_caps():
    fake = FakeOpenAI()
    LLM(app="t", client=fake, daily_limit_usd=0.0, user_daily_limit_usd=0.0).text("hi", feature="f", user_id=1)
    assert len(fake.calls) == 1


# --- the UTC day --------------------------------------------------------------------------------


def test_spend_from_the_last_microsecond_of_yesterday_does_not_count(store):
    spend(store, 50.0, at=day_start() - timedelta(microseconds=1))
    LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=1.0).check()


def test_spend_from_the_first_moment_of_today_counts(store):
    spend(store, 1.0, at=day_start())
    with pytest.raises(SpendLimitReached):
        LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=1.0).check()


def test_day_start_is_utc_midnight():
    brussels = timezone(timedelta(hours=1))
    late = datetime(2026, 12, 8, 0, 30, tzinfo=brussels)  # still Dec 7 in UTC
    assert day_start(late) == datetime(2026, 12, 7, tzinfo=timezone.utc)
    assert day_start(datetime(2026, 12, 7, 23, 59, 59, 999999, tzinfo=timezone.utc)) == datetime(
        2026, 12, 7, tzinfo=timezone.utc
    )


def test_retry_after_is_the_seconds_to_utc_midnight(store):
    spend(store, 1.0)
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=1.0)
    with pytest.raises(SpendLimitReached) as caught:
        llm.check()
    left = (day_start() + timedelta(days=1) - datetime.now(timezone.utc)).total_seconds()
    assert 1 <= caught.value.retry_after <= 86400
    assert abs(caught.value.retry_after - left) <= 2


def test_limit_reached_is_unavailable():
    # Callers that stop on LLMUnavailable stop on a reached cap too.
    assert issubclass(SpendLimitReached, LimitReached) and issubclass(UserLimitReached, LimitReached)
    assert issubclass(LimitReached, LLMUnavailable)


# --- a user's cap -------------------------------------------------------------------------------


def test_user_cap_exactly_reached_refuses(store):
    spend(store, 1.0, user_id="7")
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    with pytest.raises(UserLimitReached):
        llm.check(user_id=7)


def test_user_cap_matches_int_and_str_ids(store):
    spend(store, 1.0, user_id=7)
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    for user in (7, "7"):
        with pytest.raises(UserLimitReached):
            llm.check(user_id=user)


def test_calls_without_user_id_do_not_count_against_a_user(store):
    spend(store, 10.0)  # app-level spend, no user
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    llm.check(user_id=7)
    assert llm.allowance(7).spent_usd == 0.0


def test_a_call_with_user_id_is_recorded_for_that_user(store):
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    llm.text("hi", feature="f", user_id=7)
    assert llm.allowance(7).spent_usd > 0
    assert llm.allowance(8).spent_usd == 0


def test_user_limit_none_from_tiers_means_no_cap(store):
    spend(store, 1000.0, user_id="vip")
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0,
              user_limit=lambda uid: None if uid == "vip" else 1.0)
    llm.check(user_id="vip")
    assert llm.allowance("vip").remaining_usd is None


def test_user_limit_gets_the_id_as_text(store):
    seen = []
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_limit=lambda uid: seen.append(uid) or 1.0)
    llm.check(user_id=42)
    assert seen == ["42"]


def test_user_limit_is_not_asked_without_a_user(store):
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_limit=lambda uid: pytest.fail("asked"))
    llm.check()
    llm.text("hi", feature="f")


def test_user_cap_error_shape(store):
    spend(store, 1.0, user_id="7")
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    with pytest.raises(UserLimitReached) as caught:
        llm.check(user_id=7)
    assert "allowance" in str(caught.value) and caught.value.retry_after >= 1


def test_spend_limit_message_names_the_cap(store):
    spend(store, 2.5)
    with pytest.raises(SpendLimitReached, match=r"\$2\.5\b"):
        LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=2.5).check()


def test_forgotten_user_starts_fresh(store):
    spend(store, 1.0, user_id="7")
    store.forget_user(7)
    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=2.0, user_daily_limit_usd=1.0)
    llm.check(user_id=7)
    with pytest.raises(SpendLimitReached):
        llm.check(reserve=1.0)  # the app still paid for it


@pytest.mark.xfail(
    reason="UsageStore.record truncates user_id to 64 characters but spent_usd/tokens/forget_user compare the "
    "full str(user_id), so a user id longer than 64 characters never accumulates spend and is never capped",
    strict=True,
)
def test_long_user_ids_are_capped_too(store):
    long_id = "u" * 80
    spend(store, 1.0, user_id=long_id)
    with pytest.raises(UserLimitReached):
        LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0).check(user_id=long_id)


# --- allowance ----------------------------------------------------------------------------------


def test_allowance_over_the_cap_has_nothing_left(store):
    spend(store, 1.5, user_id="7")
    allowance = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0).allowance(7)
    assert allowance.spent_usd == pytest.approx(1.5) and allowance.remaining_usd == 0.0


def test_allowance_without_a_cap(store):
    spend(store, 0.4, user_id="7")
    allowance = LLM(app="t", client=FakeOpenAI(), store=store).allowance(7)
    assert allowance.limit_usd is None and allowance.remaining_usd is None
    assert allowance.spent_usd == pytest.approx(0.4)


def test_allowance_resets_at_next_utc_midnight(store):
    now = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
    allowance = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0).allowance(7, now=now)
    assert allowance.resets_at == datetime(2026, 12, 9, tzinfo=timezone.utc)


def test_allowance_on_a_given_day_counts_only_that_day_onwards(store):
    today = day_start()
    spend(store, 0.3, user_id="7", at=today - timedelta(hours=1))
    spend(store, 0.2, user_id="7", at=today + timedelta(minutes=1))
    llm = LLM(app="t", client=FakeOpenAI(), store=store, user_daily_limit_usd=1.0)
    assert llm.allowance(7).spent_usd == pytest.approx(0.2)
    assert llm.allowance(7).remaining_usd == pytest.approx(0.8)


def test_allowance_without_a_store():
    allowance = LLM(app="t", client=FakeOpenAI(), user_daily_limit_usd=1.0).allowance(7)
    assert allowance.spent_usd == 0.0 and allowance.remaining_usd == 1.0


# --- the 429 ------------------------------------------------------------------------------------


@pytest.fixture
def api(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lfd_llm.router import add_limit_handler

    llm = LLM(app="t", client=FakeOpenAI(), store=store, daily_limit_usd=10.0, user_daily_limit_usd=1.0)
    app = FastAPI()
    add_limit_handler(app)

    @app.get("/ask/{user_id}")
    def ask(user_id: str):
        llm.check(user_id=user_id)
        return {"ok": True}

    return TestClient(app)


def test_user_limit_429_shape(api, store):
    spend(store, 1.0, user_id="7")
    r = api.get("/ask/7")
    assert r.status_code == 429
    body = r.json()
    assert set(body) == {"detail", "code", "retry_after"}
    assert body["code"] == "ai_user_limit" and isinstance(body["retry_after"], int)
    assert r.headers["Retry-After"] == str(body["retry_after"])
    assert api.get("/ask/8").json() == {"ok": True}


def test_spend_limit_429_shape(api, store):
    spend(store, 10.0)
    r = api.get("/ask/8")
    assert r.status_code == 429
    assert r.json()["code"] == "ai_spend_limit"
    assert r.json()["detail"].startswith("Daily AI spend limit reached")
    assert r.headers["Retry-After"] == str(r.json()["retry_after"])


def test_other_llm_errors_are_not_429(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from lfd_llm.router import add_limit_handler

    app = FastAPI()
    add_limit_handler(app)

    @app.get("/boom")
    def boom():
        raise LLMUnavailable("no key")

    r = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500
