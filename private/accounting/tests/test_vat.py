"""VAT per quarter, from booking lines (app/vat.py)."""

from datetime import date

from app import vat


def line(day, account, amount, description="Factuur", entry=None):
    return {"date": day, "account": account, "amount": amount, "description": description,
            "contact": "", "document": "", "entry": entry}


# As Yuki books it: VAT on 494xxx, the return moves the total to 494900, the bank settles 494900.
YUKI_2026 = [
    line("2026-02-03", "494000", 867.48),                      # deductible VAT (reverse charge included)
    line("2026-02-10", "494020", -314.72),                     # VAT due on EU purchases (reverse charge)
    line("2026-02-12", "494010", -32.53),
    line("2026-02-20", "494300", -5.86),
    line("2026-02-11", "411020", 66.78),                       # accrual: not in a return
    line("2026-03-31", "494900", 514.37, "Btw-aangifte januari 2026 - maart 2026"),
    line("2026-03-31", "494500", -514.37, "Btw-aangifte januari 2026 - maart 2026 - Btw aftrekbaar"),
    line("2026-05-29", "550000", 514.37, "Overschrijving te uwen gunste · BTW - TERUGBETALING"),
    line("2026-05-29", "494900", -514.37, "Overschrijving te uwen gunste · BTW - TERUGBETALING"),
    line("2026-10-05", "494100", -5439.00),                    # VAT on a sale: to pay
    line("2026-11-02", "494000", 294.29),
]


def test_yuki_quarters_use_the_return_and_find_the_refund():
    out = vat.quarters(YUKI_2026, 2026, today=date(2026, 12, 7), returns={1: "filed", 4: "draft"})
    by_q = {q["quarter"]: q for q in out["quarters"]}
    assert out["found"] and [q["quarter"] for q in out["quarters"]] == [4, 3, 2, 1]
    assert by_q[1]["amount"] == 514.37 and by_q[1]["fromReturn"] and by_q[1]["status"] == "filed"
    assert by_q[1]["settled"] == {"date": "2026-05-29", "amount": 514.37}
    assert by_q[4]["amount"] == -5144.71 and by_q[4]["status"] == "draft" and by_q[4]["settled"] is None
    assert by_q[4]["due"] == "2027-01-20"
    assert by_q[2]["amount"] == 0 and by_q[2]["status"] == "to file"


def test_estimate_without_a_return_leaves_out_settlements_and_accruals():
    lines = [l for l in YUKI_2026 if "aangifte" not in l["description"].lower()]
    q1 = next(q for q in vat.quarters(lines, 2026, today=date(2026, 12, 7))["quarters"] if q["quarter"] == 1)
    assert q1["amount"] == 514.37 and not q1["fromReturn"] and q1["status"] == "to file"


def test_standard_accounts_and_a_payment_next_year():
    lines = [
        line("2025-11-04", "451000", -2100.0, entry="e1"),
        line("2025-11-20", "411000", 600.0, entry="e2"),
        line("2025-12-15", "451000", 900.0, "Overschrijving BTW", entry="e3"),  # paying Q3: a bank booking
        line("2025-12-15", "550000", -900.0, "Overschrijving BTW", entry="e3"),
    ]
    later = [line("2026-01-19", "451000", 1500.0, "BTW Q4", entry="e9"), line("2026-01-19", "550000", -1500.0, "BTW Q4", entry="e9")]
    q4 = vat.quarters(lines, 2025, later_lines=later, today=date(2026, 2, 1))["quarters"][0]
    assert q4["amount"] == -1500.0 and q4["settled"] == {"date": "2026-01-19", "amount": -1500.0}


def test_unbooked_receipts_and_dutch_due_date():
    pending = [{"date": "2026-11-20", "amount": 121.0}, {"date": "2026-09-01", "amount": 50.0}]
    q4 = vat.quarters(YUKI_2026, 2026, pending=pending, today=date(2026, 12, 7), region="nl")["quarters"][0]
    assert q4["unbooked"] == {"count": 1, "total": 121.0, "vat": 21.0}
    assert q4["due"] == "2027-01-31"


def test_books_without_vat():
    out = vat.quarters([line("2026-01-05", "700000", -100.0)], 2026, today=date(2026, 2, 1))
    assert not out["found"] and out["quarters"][0]["amount"] == 0
