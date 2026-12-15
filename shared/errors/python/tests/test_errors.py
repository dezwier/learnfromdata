from unittest import mock

import lfd_errors

DSN = "https://public@o1.ingest.de.sentry.io/1"


def test_off_without_dsn():
    with mock.patch("sentry_sdk.init") as init:
        assert lfd_errors.init("", app="x-api", environment="production") is False
        assert lfd_errors.init(None, app="x-api", environment="production") is False
    init.assert_not_called()
    assert not lfd_errors.is_on()


def test_off_in_development_and_tests(monkeypatch):
    with mock.patch("sentry_sdk.init") as init:
        for env in ("development", "dev", "local", "test", "TEST"):
            assert lfd_errors.init(DSN, app="x-api", environment=env) is False
        monkeypatch.delenv("RAILWAY_ENVIRONMENT_NAME", raising=False)
        monkeypatch.setenv("ENVIRONMENT", "development")
        assert lfd_errors.init(DSN, app="x-api") is False
    init.assert_not_called()


def _no_environment(monkeypatch):
    for name in ("ENVIRONMENT", "RAILWAY_ENVIRONMENT_NAME"):
        monkeypatch.delenv(name, raising=False)


def test_railway_environment_wins_over_environment(monkeypatch):
    _no_environment(monkeypatch)
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_NAME", "staging")
    monkeypatch.setenv("ENVIRONMENT", "production")
    with mock.patch("sentry_sdk.init") as init, mock.patch("sentry_sdk.set_tag"):
        assert lfd_errors.init(DSN, app="x-api") is True
    assert init.call_args.kwargs["environment"] == "staging"


def test_on_errors_only_with_railway_release(monkeypatch):
    _no_environment(monkeypatch)
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", "abcdef1234567890")
    with mock.patch("sentry_sdk.init") as init, mock.patch("sentry_sdk.set_tag"):
        assert lfd_errors.init(DSN, app="x-api") is True
    kwargs = init.call_args.kwargs
    assert kwargs["release"] == "x-api@abcdef123456"
    assert kwargs["environment"] == "production"
    assert kwargs["traces_sample_rate"] == 0
    assert kwargs["max_request_body_size"] == "never"
    assert "send_default_pii" not in kwargs
    assert lfd_errors.is_on()

    with mock.patch("sentry_sdk.capture_exception") as capture:
        err = ValueError("boom")
        lfd_errors.capture(err)
    capture.assert_called_once_with(err)


def test_capture_is_a_no_op_when_off():
    lfd_errors.init("", app="x-api")
    with mock.patch("sentry_sdk.capture_exception") as capture:
        lfd_errors.capture(ValueError("boom"))
        lfd_errors.tag("request_id", "r1")
    capture.assert_not_called()


def test_real_sentry_accepts_the_options(monkeypatch):
    """Not mocked: sentry_sdk.init must accept every option we pass (Sentry 3 dropped some)."""
    import sentry_sdk

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    try:
        assert lfd_errors.init(DSN, app="x-api", release="1") is True
    finally:
        sentry_sdk.init(dsn=None)
