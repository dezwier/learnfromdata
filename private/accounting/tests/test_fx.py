from datetime import date

from app import fx, reports


def test_foreign_invoices_are_shown_in_euro(monkeypatch):
    """An invoice in dollars is in euro at the ECB rate of its date; the original stays with it."""
    monkeypatch.setattr(fx, "rate", lambda cur, day: {"USD": 0.9}.get(cur))
    docs = [{"id": "a", "kind": "purchase", "date": "2026-06-02", "amount": 100.0, "currency": "USD"},
            {"id": "b", "kind": "purchase", "date": "2026-06-02", "amount": 50.0, "currency": "EUR"},
            {"id": "c", "kind": "purchase", "date": "2026-06-02", "amount": 70.0, "currency": "XYZ"}]
    got = fx.to_euro(docs)
    assert got[0]["amount"] == 90.0 and got[0]["foreign"] == {"currency": "USD", "amount": 100.0, "rate": 0.9}
    assert got[1] == docs[1]
    assert got[2]["amount"] == 70.0 and got[2]["foreign"]["rate"] is None  # no rate: as it is, said so
    # Booked and open in euro in the books: not "partially paid" because of the currency.
    rows = reports.invoices(got[:1], [{"document": "a", "open": 90.0, "due": "2099-01-01"}], set(), date(2026, 6, 3))
    assert rows[0]["status"] == "open" and rows[0]["foreign"]["currency"] == "USD"


def test_euro_needs_no_rate():
    assert fx.rate("EUR", "2026-06-02") == 1.0
