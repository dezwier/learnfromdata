from app import main


def test_the_booked_euro_amount_counts():
    """The books have no currency on a document: 108 zloty is 108. Booked, its supplier account has
    the euro amount: that one counts, the document's stays with it."""
    docs = [{"id": "t", "kind": "purchase", "date": "2026-06-02", "amount": 108.0},
            {"id": "e", "kind": "purchase", "date": "2026-06-02", "amount": 50.0},
            {"id": "p", "kind": "purchase", "date": "2026-06-02", "amount": 70.0}]
    lines = [{"account": "440000", "document": "t", "amount": -25.2}, {"account": "611000", "document": "t", "amount": 20.83},
             {"account": "440000", "document": "t", "amount": 25.2},  # its payment
             {"account": "440000", "document": "e", "amount": -50.0}]
    got = main.in_euro(docs, lines)
    assert got[0]["amount"] == 25.2 and got[0]["foreign"] == {"amount": 108.0}
    assert got[1] == docs[1] and got[2] == docs[2]  # same in euro; not booked yet
