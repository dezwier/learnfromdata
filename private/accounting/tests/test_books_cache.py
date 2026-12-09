"""The books are read once a day and kept on disk; when the platform refuses, the last answer is shown."""

from datetime import date

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app import main
from app.ledger import LedgerError


class CountingLedger:
    platform = "yuki"
    can_upload = False

    def __init__(self):
        self.calls = 0
        self.refuse = False

    def account_names(self, company):
        self.calls += 1
        if self.refuse:
            raise LedgerError("Daily limit exceeded")
        return {"400000": f"Suppliers {self.calls}"}


def setup(monkeypatch, tmp_path, ledger):
    monkeypatch.setenv("ACCOUNTING_DB", str(tmp_path / "a.db"))
    monkeypatch.setenv("ACCOUNTING_SECRET", Fernet.generate_key().decode())
    v = main.Viewer("me@example.com", ledger, "connected", False)
    token = main._viewer.set(v)
    main.clear_cache(everyone=True)
    return token


def test_read_once_a_day_and_again_on_refresh(monkeypatch, tmp_path):
    led = CountingLedger()
    token = setup(monkeypatch, tmp_path, led)
    try:
        assert main.account_names("adm") == {"400000": "Suppliers 1"}
        assert main.account_names("adm") == {"400000": "Suppliers 1"}
        assert led.calls == 1
        # Tomorrow it is read again.
        later = main.time.time() + 86400
        monkeypatch.setattr(main.time, "time", lambda: later)
        assert main.account_names("adm") == {"400000": "Suppliers 2"}
        # Refresh reads again too.
        main.clear_cache()
        assert main.account_names("adm") == {"400000": "Suppliers 3"} and led.calls == 3
    finally:
        main._viewer.reset(token)


def test_a_restart_starts_from_disk(monkeypatch, tmp_path):
    led = CountingLedger()
    token = setup(monkeypatch, tmp_path, led)
    try:
        main.account_names("adm")
        with main._cache_lock:
            main._cache.clear()  # what a deploy does
        assert main.account_names("adm") == {"400000": "Suppliers 1"} and led.calls == 1
    finally:
        main._viewer.reset(token)


@main.app.get("/api/{admin_id}/test-names")
def _names(admin_id: str) -> dict:  # a page that reads the books, for these tests only
    return main.account_names(admin_id)


def test_when_refused_the_last_answer_is_shown_with_a_note(monkeypatch, tmp_path):
    led = CountingLedger()
    setup(monkeypatch, tmp_path, led)
    monkeypatch.setattr(main, "resolve_viewer", lambda request: main.Viewer("me@example.com", led, "connected", False))
    c = TestClient(main.app)
    first = c.get("/api/adm/test-names")
    assert first.status_code == 200 and "X-Books-From" not in first.headers
    c_token = main._viewer.set(main.resolve_viewer(None))
    try:
        main.clear_cache()  # Refresh, then Yuki says no
    finally:
        main._viewer.reset(c_token)
    led.refuse = True
    res = c.get("/api/adm/test-names")
    assert res.status_code == 200, res.text
    assert res.json() == {"400000": "Suppliers 1"}
    assert res.headers["X-Books-Why"] == "Daily%20limit%20exceeded"
    assert int(res.headers["X-Books-From"]) > 0


def test_refused_without_anything_read_says_why_not_updating(monkeypatch, tmp_path):
    led = CountingLedger()
    led.refuse = True
    setup(monkeypatch, tmp_path, led)
    monkeypatch.setattr(main, "resolve_viewer", lambda request: main.Viewer("me@example.com", led, "connected", False))
    monkeypatch.setattr(main, "company_list", lambda: [{"id": "adm", "startYear": date.today().year}])
    monkeypatch.setattr(main, "balances_at", lambda *a: main.cached(("x",), lambda: led.account_names("adm")))
    res = TestClient(main.app).get("/api/adm/income-expenses")
    assert res.status_code == 424 and "Daily limit exceeded" in res.json()["detail"]
