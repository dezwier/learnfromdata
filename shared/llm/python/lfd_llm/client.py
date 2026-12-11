"""The one way the apps call OpenAI: text, JSON, streams, vision, images, speech-to-text, embeddings.

Every call is billed into a `Usage` (tokens, images, audio, USD) and recorded in the app's
`UsageStore` with the feature that made it, so each app can cap its spend and the platform
can chart it. The OpenAI SDK retries rate limits and server errors itself (`max_retries`).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from .pricing import Usage, cost_usd, image_cost, reserve_usd
from .usage import UsageStore, day_start

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-6.1-terra"  # gpt-5-mini was shut down on 2026-12-11
DEFAULT_IMAGE_MODEL = "gpt-image-2.5-flare"  # gpt-image-1 was shut down in Oct 2026
DEFAULT_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class LLMError(RuntimeError):
    """The call failed (bad request, invalid JSON twice, network after retries)."""


class LLMUnavailable(LLMError):
    """No key, a rejected key, no credit left, or rate limited after retries: stop, don't loop."""


class LimitReached(LLMUnavailable):
    """A daily spend cap is reached. `retry_after`: seconds until it resets (UTC midnight)."""

    def __init__(self, message: str, *, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after


class SpendLimitReached(LimitReached):
    """The app's daily spend cap is reached: nobody's calls go through until tomorrow."""


class UserLimitReached(LimitReached):
    """One user's daily spend cap is reached: that user's calls stop until tomorrow."""


@dataclass
class Allowance:
    """What one user may still spend today (`limit_usd` None: no cap)."""

    limit_usd: float | None
    spent_usd: float
    resets_at: datetime

    @property
    def remaining_usd(self) -> float | None:
        return None if self.limit_usd is None else max(0.0, self.limit_usd - self.spent_usd)


@dataclass
class Result:
    value: Any
    usage: Usage


def _is_reasoning_model(model: str) -> bool:
    key = model.strip().lower()
    return key.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return "image/jpeg"


def parse_json(text: str) -> Any:
    """JSON from a model reply, tolerating a ```json fence around it."""
    text = (text or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return json.loads(fenced.group(1) if fenced else text)


class LLM:
    def __init__(
        self,
        *,
        app: str,
        api_key: str | None = None,
        store: UsageStore | None = None,
        model: str = DEFAULT_MODEL,
        image_model: str = DEFAULT_IMAGE_MODEL,
        image_size: str = "1024x1024",
        image_quality: str = "low",
        transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        daily_limit_usd: float | None = None,
        user_daily_limit_usd: float | None = None,
        user_limit: Callable[[str], float | None] | None = None,
        timeout: float = 120,
        max_retries: int = 2,
        client: Any = None,
    ):
        self.app = app
        self.store = store
        self.model = model
        self.image_model = image_model
        self.image_size = image_size
        self.image_quality = image_quality
        self.transcribe_model = transcribe_model
        self.embedding_model = embedding_model
        self.daily_limit_usd = daily_limit_usd
        self.user_daily_limit_usd = user_daily_limit_usd
        self._user_limit = user_limit
        self._api_key = api_key
        self._timeout = timeout
        self._max_retries = max_retries
        self._client = client

    @classmethod
    def from_env(cls, app: str, *, store: UsageStore | None = None, **overrides: Any) -> "LLM":
        """OPENAI_API_KEY, OPENAI_MODEL, OPENAI_IMAGE_MODEL, OPENAI_IMAGE_SIZE, OPENAI_IMAGE_QUALITY,
        OPENAI_TRANSCRIBE_MODEL, OPENAI_EMBEDDING_MODEL, LLM_DAILY_LIMIT_USD, LLM_USER_DAILY_LIMIT_USD
        (all optional but the key)."""
        env = os.environ
        limit = env.get("LLM_DAILY_LIMIT_USD", "").strip()
        user_limit = env.get("LLM_USER_DAILY_LIMIT_USD", "").strip()
        settings: dict[str, Any] = {
            "api_key": env.get("OPENAI_API_KEY", "").strip() or None,
            "model": env.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL,
            "image_model": env.get("OPENAI_IMAGE_MODEL", "").strip() or DEFAULT_IMAGE_MODEL,
            "image_size": env.get("OPENAI_IMAGE_SIZE", "").strip() or "1024x1024",
            "image_quality": env.get("OPENAI_IMAGE_QUALITY", "").strip() or "low",
            "transcribe_model": env.get("OPENAI_TRANSCRIBE_MODEL", "").strip() or DEFAULT_TRANSCRIBE_MODEL,
            "embedding_model": env.get("OPENAI_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
            "daily_limit_usd": float(limit) if limit else None,
            "user_daily_limit_usd": float(user_limit) if user_limit else None,
        }
        settings.update(overrides)
        return cls(app=app, store=store, **settings)

    # ---- plumbing -------------------------------------------------------------------------------

    @property
    def configured(self) -> bool:
        return bool(self._client or self._api_key)

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise LLMUnavailable("OPENAI_API_KEY is not set")
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key, timeout=self._timeout, max_retries=self._max_retries)
        return self._client

    # ---- limits ---------------------------------------------------------------------------------

    def limit_for(self, user_id: Any) -> float | None:
        """One user's daily cap in USD: `user_limit(user_id)` when given (tiers), else
        `user_daily_limit_usd`. None: no cap for this user."""
        if self._user_limit is not None:
            return self._user_limit(str(user_id))
        return self.user_daily_limit_usd

    def allowance(self, user_id: Any, *, now: datetime | None = None) -> Allowance:
        """What `user_id` has spent today and may still spend."""
        start = day_start(now)
        spent = self.store.spent_usd(start, user_id=user_id) if self.store is not None else 0.0
        return Allowance(self.limit_for(user_id), spent, start + timedelta(days=1))

    def check(self, *, user_id: Any = None, reserve: float = 0.0) -> None:
        """Raise `SpendLimitReached` or `UserLimitReached` when a call costing `reserve` USD would
        go over today's caps. Every call runs this itself; call it before work that does not go
        through `LLM` (or before queueing a job) to refuse early."""
        if self.store is None:
            return
        start = day_start()
        retry_after = max(1, int((start + timedelta(days=1) - datetime.now(timezone.utc)).total_seconds()))
        if self.daily_limit_usd is not None and \
                self.store.spent_usd(start) + reserve >= self.daily_limit_usd:
            raise SpendLimitReached(
                f"Daily AI spend limit reached (${self.daily_limit_usd:g}). Try again tomorrow.",
                retry_after=retry_after)
        if user_id is None:
            return
        limit = self.limit_for(user_id)
        if limit is not None and self.store.spent_usd(start, user_id=user_id) + reserve >= limit:
            raise UserLimitReached("You have used today's AI allowance. Try again tomorrow.",
                                   retry_after=retry_after)

    def _guard(self, reserve: float, user_id: Any = None) -> None:
        self.check(user_id=user_id, reserve=reserve)

    def _record(self, usage: Usage, *, quality: str | None = None) -> Usage:
        if not usage.cost_usd:
            cost_usd(usage, quality=quality)
        if self.store is not None:
            self.store.record(usage)
        logger.info("llm %s/%s %s in=%d out=%d $%.5f", self.app, usage.feature, usage.model,
                    usage.input_tokens, usage.output_tokens, usage.cost_usd)
        return usage

    def _call(self, fn, **kwargs):
        try:
            return fn(**kwargs)
        except Exception as exc:
            raise self._translate(exc) from exc

    @staticmethod
    def _translate(exc: Exception) -> Exception:
        import openai

        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            return LLMUnavailable(f"OpenAI refused the key: {exc}")
        if isinstance(exc, openai.RateLimitError):
            return LLMUnavailable(f"OpenAI rate or credit limit: {exc}")
        if isinstance(exc, openai.OpenAIError):
            return LLMError(f"OpenAI error: {exc}")
        return exc

    def _chat_kwargs(self, model: str, messages: list[dict], *, max_output_tokens: int | None,
                     temperature: float | None, reasoning: str | None) -> dict:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if _is_reasoning_model(model):
            if max_output_tokens:
                kwargs["max_completion_tokens"] = max_output_tokens
            if reasoning:
                kwargs["reasoning_effort"] = reasoning
        else:
            if max_output_tokens:
                kwargs["max_tokens"] = max_output_tokens
            if temperature is not None:
                kwargs["temperature"] = temperature
        return kwargs

    def _complete(self, kwargs: dict):
        """chat.completions.create; drops reasoning_effort once if the model rejects it."""
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            import openai

            if isinstance(exc, openai.BadRequestError) and "reasoning_effort" in kwargs \
                    and "reasoning" in str(exc).lower():
                kwargs.pop("reasoning_effort")
                return self._call(self.client.chat.completions.create, **kwargs)
            raise self._translate(exc) from exc

    @staticmethod
    def _chat_usage(feature: str, model: str, user_id: Any, usage: Any) -> Usage:
        details = getattr(usage, "prompt_tokens_details", None)
        return Usage(
            feature=feature, model=model, user_id=None if user_id is None else str(user_id),
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            cached_tokens=int(getattr(details, "cached_tokens", 0) or 0) if details else 0,
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )

    @staticmethod
    def messages(prompt: str, *, system: str | None = None, images: Sequence[bytes] = ()) -> list[dict]:
        content: Any = prompt
        if images:
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {
                    "url": f"data:{_mime(img)};base64,{base64.b64encode(img).decode()}"}}
                for img in images
            ]
        out = [{"role": "system", "content": system}] if system else []
        return out + [{"role": "user", "content": content}]

    # ---- calls ----------------------------------------------------------------------------------

    def text(self, messages: list[dict] | str, *, feature: str, model: str | None = None,
             user_id: Any = None, max_output_tokens: int | None = None, temperature: float | None = None,
             reasoning: str | None = None, json_mode: bool = False) -> Result:
        """A reply to `messages` (a list of {role, content}, or one user prompt)."""
        model = model or self.model
        if isinstance(messages, str):
            messages = self.messages(messages)
        self._guard(reserve_usd(model, max_output_tokens or 4_000), user_id)
        kwargs = self._chat_kwargs(model, messages, max_output_tokens=max_output_tokens,
                                   temperature=temperature, reasoning=reasoning)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._complete(kwargs)
        usage = self._record(self._chat_usage(feature, model, user_id, response.usage))
        choice = response.choices[0] if response.choices else None
        text = (choice.message.content if choice and choice.message else None) or ""
        return Result(text, usage)

    def json(self, prompt: str | list[dict], *, feature: str, system: str | None = None,
             images: Sequence[bytes] = (), model: str | None = None, user_id: Any = None,
             max_output_tokens: int | None = None, temperature: float | None = None,
             reasoning: str | None = None, attempts: int = 2) -> Result:
        """A parsed JSON reply. The prompt should describe the JSON it wants; retried once if invalid."""
        if isinstance(prompt, str):
            messages = self.messages(prompt, system=system or "Reply with one valid JSON object only.",
                                     images=images)
        else:
            messages = list(prompt)
        if not any("json" in str(m.get("content", "")).lower() for m in messages):
            # OpenAI's JSON mode refuses requests whose messages never mention JSON.
            messages.insert(0, {"role": "system", "content": "Reply with one valid JSON object only."})
        last: Exception | None = None
        total: Usage | None = None
        for _ in range(max(1, attempts)):
            result = self.text(messages, feature=feature, model=model, user_id=user_id,
                               max_output_tokens=max_output_tokens, temperature=temperature,
                               reasoning=reasoning, json_mode=True)
            total = result.usage if total is None else _merge(total, result.usage)
            try:
                return Result(parse_json(result.value), total)
            except ValueError as exc:
                last = exc
                logger.info("llm %s/%s: invalid JSON, retrying (%s)", self.app, feature, str(exc)[:120])
        raise LLMError(f"No valid JSON from {model or self.model}") from last

    def stream(self, messages: list[dict] | str, *, feature: str, model: str | None = None,
               user_id: Any = None, max_output_tokens: int | None = None, temperature: float | None = None,
               reasoning: str | None = None) -> Iterator[str]:
        """Text deltas as they come; usage is recorded when the stream ends."""
        model = model or self.model
        if isinstance(messages, str):
            messages = self.messages(messages)
        self._guard(reserve_usd(model, max_output_tokens or 4_000), user_id)
        kwargs = self._chat_kwargs(model, messages, max_output_tokens=max_output_tokens,
                                   temperature=temperature, reasoning=reasoning)
        kwargs.update(stream=True, stream_options={"include_usage": True})
        stream = self._complete(kwargs)
        usage = None
        try:
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                for choice in chunk.choices or []:
                    delta = getattr(choice.delta, "content", None)
                    if delta:
                        yield delta
        except Exception as exc:
            raise self._translate(exc) from exc
        finally:
            if usage is not None:
                self._record(self._chat_usage(feature, model, user_id, usage))

    def image(self, prompt: str, *, feature: str, model: str | None = None, size: str | None = None,
              quality: str | None = None, user_id: Any = None) -> Result:
        """One generated image as bytes (PNG for gpt-image models)."""
        model = model or self.image_model
        size = size or self.image_size
        quality = quality or self.image_quality
        self._guard(image_cost(model, quality=quality), user_id)
        kwargs: dict[str, Any] = {"model": model, "prompt": prompt, "size": size, "n": 1}
        if model.startswith("dall-e"):
            kwargs["response_format"] = "b64_json"
            kwargs["quality"] = "hd" if quality == "high" else "standard"
        else:
            kwargs["quality"] = quality
        response = self._call(self.client.images.generate, **kwargs)
        data = base64.b64decode(response.data[0].b64_json)
        raw = getattr(response, "usage", None)
        details = getattr(raw, "input_tokens_details", None)
        usage = Usage(
            feature=feature, model=model, user_id=None if user_id is None else str(user_id), images=1,
            input_tokens=int(getattr(raw, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw, "output_tokens", 0) or 0),
            extra={"text_in": int(getattr(details, "text_tokens", 0) or 0) if details else
                   int(getattr(raw, "input_tokens", 0) or 0),
                   "image_in": int(getattr(details, "image_tokens", 0) or 0) if details else 0},
        )
        return Result(data, self._record(usage, quality=quality))

    def transcribe(self, audio: bytes, *, feature: str, filename: str = "audio.m4a", model: str | None = None,
                   language: str | None = None, prompt: str | None = None, user_id: Any = None,
                   seconds: float = 0.0) -> Result:
        """Speech to text. Pass `seconds` (clip length) for models that bill by duration."""
        model = model or self.transcribe_model
        self._guard(0.01, user_id)
        kwargs: dict[str, Any] = {"model": model, "file": (filename, audio)}
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["prompt"] = prompt
        response = self._call(self.client.audio.transcriptions.create, **kwargs)
        raw = getattr(response, "usage", None)
        usage = Usage(feature=feature, model=model, user_id=None if user_id is None else str(user_id),
                      audio_seconds=float(getattr(raw, "seconds", 0) or seconds or 0))
        if raw is not None and getattr(raw, "type", "") == "tokens":
            usage.input_tokens = int(getattr(raw, "input_tokens", 0) or 0)
            usage.output_tokens = int(getattr(raw, "output_tokens", 0) or 0)
        text = response if isinstance(response, str) else getattr(response, "text", "")
        return Result((text or "").strip(), self._record(usage))

    def embed(self, texts: Sequence[str], *, feature: str, model: str | None = None,
              user_id: Any = None) -> Result:
        """One vector per text, in order."""
        model = model or self.embedding_model
        self._guard(0.0, user_id)
        response = self._call(self.client.embeddings.create, model=model, input=list(texts))
        vectors = [row.embedding for row in sorted(response.data, key=lambda r: r.index)]
        usage = Usage(feature=feature, model=model, user_id=None if user_id is None else str(user_id),
                      input_tokens=int(getattr(response.usage, "prompt_tokens", 0) or 0))
        return Result(vectors, self._record(usage))


def _merge(a: Usage, b: Usage) -> Usage:
    return Usage(
        feature=a.feature, model=a.model, user_id=a.user_id,
        input_tokens=a.input_tokens + b.input_tokens, cached_tokens=a.cached_tokens + b.cached_tokens,
        output_tokens=a.output_tokens + b.output_tokens, images=a.images + b.images,
        audio_seconds=a.audio_seconds + b.audio_seconds, cost_usd=a.cost_usd + b.cost_usd,
    )
