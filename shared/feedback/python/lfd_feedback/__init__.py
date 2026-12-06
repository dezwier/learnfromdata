"""Feedback from the website and the apps, mailed to the studio. See ../SPEC.md."""


import json
import logging
import os
import re
import smtplib
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class DeliveryError(RuntimeError):
    """The message could not be sent (nothing configured, or the provider refused)."""


@dataclass
class Mailer:
    """Resend first, SMTP otherwise. ``from_env`` reads the ``FEEDBACK_*`` variables."""

    to_email: str = ""
    from_email: str = ""
    resend_api_key: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_tls: bool = True

    @classmethod
    def from_env(cls, env: Optional[dict] = None) -> "Mailer":
        e = os.environ if env is None else env
        return cls(
            to_email=e.get("FEEDBACK_TO_EMAIL", "").strip(),
            from_email=e.get("FEEDBACK_FROM_EMAIL", "").strip(),
            resend_api_key=e.get("FEEDBACK_RESEND_API_KEY", "").strip(),
            smtp_host=e.get("FEEDBACK_SMTP_HOST", "").strip(),
            smtp_port=int(e.get("FEEDBACK_SMTP_PORT", "587") or 587),
            smtp_username=e.get("FEEDBACK_SMTP_USERNAME", "").strip(),
            smtp_password=e.get("FEEDBACK_SMTP_PASSWORD", "").strip(),
            smtp_tls=e.get("FEEDBACK_SMTP_USE_TLS", "true").strip().lower() not in ("0", "false", "no"),
        )

    @property
    def configured(self) -> bool:
        return bool(self.to_email and self.from_email and (self.resend_api_key or self.smtp_host))

    def send(self, subject: str, body: str, reply_to: str) -> str:
        """Returns the provider used. Raises ``DeliveryError``."""
        if not self.configured:
            raise DeliveryError("Set FEEDBACK_TO_EMAIL, FEEDBACK_FROM_EMAIL and FEEDBACK_RESEND_API_KEY (or FEEDBACK_SMTP_HOST).")
        if self.resend_api_key:
            self._resend(subject, body, reply_to)
            return "resend"
        self._smtp(subject, body, reply_to)
        return "smtp"

    def _resend(self, subject: str, body: str, reply_to: str) -> None:
        payload = {"from": self.from_email, "to": [self.to_email], "reply_to": [reply_to], "subject": subject, "text": body}
        request = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.resend_api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=15):
                pass
        except urllib.error.HTTPError as exc:
            raise DeliveryError(f"Resend refused: {exc.code} {exc.read()[:300]!r}") from exc
        except OSError as exc:
            raise DeliveryError(f"Resend unreachable: {exc}") from exc

    def _smtp(self, subject: str, body: str, reply_to: str) -> None:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"], msg["Reply-To"] = subject, self.from_email, self.to_email, reply_to
        msg.set_content(body)
        try:
            with smtplib.SMTP(host=self.smtp_host, port=self.smtp_port, timeout=15) as server:
                if self.smtp_tls:
                    server.starttls()
                if self.smtp_username:
                    server.login(self.smtp_username, self.smtp_password)
                server.send_message(msg)
        except (smtplib.SMTPException, OSError) as exc:
            raise DeliveryError(f"SMTP failed: {exc}") from exc


@dataclass
class Submission:
    email: str
    message: str
    source: str = ""
    app_version: str = ""
    platform: str = ""

    def problems(self) -> list[str]:
        out = []
        if not _EMAIL.match(self.email.strip()):
            out.append("email: not a valid address")
        if not self.message.strip():
            out.append("message: required")
        if len(self.message) > 4000:
            out.append("message: at most 4000 characters")
        if len(self.app_version) > 40 or len(self.source) > 80 or len(self.platform) > 20:
            out.append("source, app_version or platform too long")
        return out

    def subject(self) -> str:
        # "talivo", "talivo.org" and "learnfromdata.ai/talivo" all name Talivo.
        name = self.source.strip().rstrip("/").rsplit("/", 1)[-1].split(".")[0]
        name = name.replace("-", " ").title() or "Learn from Data"
        return f"{name} feedback"

    def body(self, client: str = "", user_agent: str = "") -> str:
        lines = [
            f"From: {self.email.strip()}",
            f"Source: {self.source.strip() or 'n/a'}",
            f"App version: {self.app_version.strip() or 'n/a'}",
            f"Platform: {self.platform.strip() or 'n/a'}",
        ]
        if client:
            lines.append(f"Client: {client}")
        if user_agent:
            lines.append(f"User-Agent: {user_agent}")
        return "\n".join(lines) + "\n\n" + self.message.strip() + "\n"


@dataclass
class RateLimit:
    """At most ``limit`` submissions per client in ``window`` seconds (in memory, per process)."""

    limit: int = 5
    window: float = 600.0
    clock: Callable[[], float] = time.monotonic
    _seen: dict = field(default_factory=lambda: defaultdict(deque))

    def allow(self, client: str) -> bool:
        now = self.clock()
        hits = self._seen[client]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


def router(mailer: Optional[Mailer] = None, *, rate: Optional[RateLimit] = None, path: str = "/feedback"):
    """``POST {path}`` ``{email, message, source, app_version, platform, honeypot}`` -> ``{ok: true}``.

    Public: no login. A filled ``honeypot`` (a field people never see) is accepted and
    dropped. 422 bad input, 429 too many from one client, 503 when mail is not set up.
    """
    from fastapi import APIRouter, HTTPException, Request
    from fastapi.concurrency import run_in_threadpool
    from pydantic import BaseModel

    mail = mailer or Mailer.from_env()
    limit = rate or RateLimit()

    class FeedbackIn(BaseModel):
        email: str = ""
        message: str = ""
        source: Optional[str] = None
        app_version: Optional[str] = None
        platform: Optional[str] = None
        honeypot: Optional[str] = None

    r = APIRouter(tags=["feedback"])

    @r.post(path)
    async def send_feedback(body: FeedbackIn, request: Request):
        if (body.honeypot or "").strip():
            return {"ok": True}
        sub = Submission(
            email=body.email, message=body.message, source=body.source or "",
            app_version=body.app_version or "", platform=body.platform or "",
        )
        problems = sub.problems()
        if problems:
            raise HTTPException(status_code=422, detail="; ".join(problems))
        client = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() or (
            request.client.host if request.client else "unknown"
        )
        if not limit.allow(client):
            raise HTTPException(status_code=429, detail="Too many messages. Please try again later.")
        try:
            provider = await run_in_threadpool(
                mail.send, sub.subject(), sub.body(client, request.headers.get("user-agent", "")), sub.email.strip()
            )
        except DeliveryError as exc:
            logger.error("feedback not sent: %s", exc)
            raise HTTPException(status_code=503, detail="Feedback is temporarily unavailable.") from exc
        logger.info("feedback from %s sent via %s", sub.source or "unknown", provider)
        return {"ok": True}

    return r


__all__ = ["DeliveryError", "Mailer", "RateLimit", "Submission", "router"]
