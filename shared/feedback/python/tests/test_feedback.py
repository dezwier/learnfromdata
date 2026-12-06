import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lfd_feedback import DeliveryError, Mailer, RateLimit, Submission, router


class FakeMailer(Mailer):
    def __init__(self, fail=False):
        super().__init__(to_email="me@x.org", from_email="app@x.org", resend_api_key="k")
        self.fail = fail
        self.sent = []

    def send(self, subject, body, reply_to):
        if self.fail:
            raise DeliveryError("down")
        self.sent.append((subject, body, reply_to))
        return "fake"


def client(mailer, rate=None):
    app = FastAPI()
    app.include_router(router(mailer, rate=rate), prefix="/api")
    return TestClient(app)


def test_sends_with_app_name_and_details():
    m = FakeMailer()
    r = client(m).post("/api/feedback", json={
        "email": "ann@example.com", "message": " Love it ", "source": "mesozoica",
        "app_version": "1.4.0", "platform": "ios"})
    assert r.json() == {"ok": True}
    subject, body, reply_to = m.sent[0]
    assert subject == "Mesozoica feedback" and reply_to == "ann@example.com"
    assert "App version: 1.4.0" in body and "Platform: ios" in body and body.endswith("Love it\n")


def test_honeypot_validation_rate_and_outage():
    m = FakeMailer()
    c = client(m, rate=RateLimit(limit=2, window=60))
    assert c.post("/api/feedback", json={"email": "a@b.co", "message": "x", "honeypot": "bot"}).json() == {"ok": True}
    assert m.sent == []
    assert c.post("/api/feedback", json={"email": "nope", "message": "x"}).status_code == 422
    assert c.post("/api/feedback", json={"email": "a@b.co", "message": "  "}).status_code == 422
    assert c.post("/api/feedback", json={"email": "a@b.co", "message": "x"}).status_code == 200
    assert c.post("/api/feedback", json={"email": "a@b.co", "message": "y"}).status_code == 200
    assert c.post("/api/feedback", json={"email": "a@b.co", "message": "z"}).status_code == 429
    assert client(FakeMailer(fail=True)).post("/api/feedback", json={"email": "a@b.co", "message": "x"}).status_code == 503


def test_mailer_from_env_and_unconfigured():
    m = Mailer.from_env({"FEEDBACK_TO_EMAIL": "me@x.org", "FEEDBACK_FROM_EMAIL": "a@x.org", "FEEDBACK_SMTP_HOST": "smtp.x", "FEEDBACK_SMTP_USE_TLS": "false"})
    assert m.configured and m.smtp_tls is False and m.smtp_port == 587
    with pytest.raises(DeliveryError):
        Mailer.from_env({}).send("s", "b", "a@b.co")
    assert Submission("a@b.co", "hi", source="talivo.org").subject() == "Talivo feedback"
    assert Submission("a@b.co", "hi", source="learnfromdata.ai/cycle-travels").subject() == "Cycle Travels feedback"
    assert Submission("a@b.co", "hi").subject() == "Learn from Data feedback"
