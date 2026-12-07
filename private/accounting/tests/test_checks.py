from datetime import date

from app import checks


def bank(day, amount, summary, status="booked"):
    return {"date": day, "amount": amount, "summary": summary, "status": status}


RENT = "Doorlopende opdracht · HUUR · DE WAELE DESIR?"
SALARY = "Doorlopende opdracht · LOON · DE WAELE DESIR?"


def test_missing_rent_months_are_flagged_but_stopped_salary_is_not():
    rows = [bank(f"2026-{m:02d}-01", -305.0, RENT) for m in (1, 2, 3, 4, 5, 6, 9, 12)]
    rows += [bank(f"2026-{m:02d}-01", -2200.0, SALARY) for m in (1, 2, 3, 4)]
    found = checks.missing_standing_orders(rows)
    assert len(found) == 1
    assert found[0]["amount"] == 1220
    assert [i["date"] for i in found[0]["items"]] == ["2026-07-01", "2026-08-01", "2026-10-01", "2026-11-01"]
    assert "Jul, Aug, Oct, Nov" in found[0]["text"]


def test_catch_up_payment_covers_missing_rent():
    rows = [bank(f"2026-{m:02d}-01", -305.0, RENT) for m in (1, 2, 3, 4, 5, 6, 9, 12)]
    rows.append(bank("2026-12-03", -915.0, "Enkelvoudige overschrijving · Huur juli augustus oktober"))
    found = checks.missing_standing_orders(rows)
    assert found[0]["amount"] == 305  # one month left
    rows.append(bank("2026-12-04", -305.0, "Enkelvoudige overschrijving · huur november"))
    assert checks.missing_standing_orders(rows) == []


def inv(contact, amount, day, status="overdue", open_=None, kind="purchase"):
    return {"kind": kind, "contact": contact, "amount": amount, "date": day, "status": status,
            "open": amount if open_ is None else open_, "description": "d", "reference": "r"}


def test_invoice_checks():
    rows = [
        inv("Monizze", 183.72, "2026-02-01"), inv("Monizze", 183.72, "2026-02-01"),
        inv("TESLA POLAND", 95.19, "2026-01-02"), inv("Telenet", 74.49, "2026-11-12", status="open"),
        inv("Xerius", -1188.30, "2026-12-02", status="open"), inv("Woest", 88.0, "2026-11-13", status="pending"),
        inv("Paid Co", 10.0, "2026-01-01", status="paid", open_=0),
    ]
    dupes = checks.duplicate_invoices(rows)
    assert dupes[0]["amount"] == 183.72 and dupes[0]["items"][0]["text"].startswith("Monizze · 2×")
    old = checks.old_unpaid_invoices(rows, date(2026, 12, 2))
    assert [i["text"] for i in old[0]["items"]] == ["Monizze · 2 invoices", "TESLA POLAND · 1 invoice"]
    assert checks.open_credit_notes(rows)[0]["amount"] == -1188.30
    assert checks.pending_documents(rows)[0]["amount"] == 88.0


def bal(code, amount):
    return {"code": code, "name": "", "amount": amount}


def test_balance_checks_only_flag_the_unusual_side():
    found = {c["id"]: c for c in checks.balance_checks([
        bal("440000", 1475.49), bal("455000", -2493.44), bal("499900", 658.68),
        bal("400000", 15246.0), bal("453500", 0), bal("470000", -20575),
    ])}
    assert set(found) == {"balance-4400-debit", "balance-4550-credit", "balance-4999", "balance-4700-credit"}
    assert found["balance-4400-debit"]["level"] == "action" and found["balance-4400-debit"]["amount"] == 1475.49
    # Net salary account in the company's favour: salary paid without a payslip.
    overpaid = checks.balance_checks([bal("455000", 3506.56)])
    assert [(c["id"], c["level"], c["amount"]) for c in overpaid] == [("balance-4550-debit", "action", 3506.56)]
    assert checks.balance_checks([bal("440000", -7000)]) == []


def test_run_all_puts_actions_first_and_dedupes_unknown_account():
    bank_rows = [bank("2026-12-01", -658.68, "card", status="unmatched")]
    found = checks.run_all(bank_rows, [inv("Woest", 88.0, "2026-11-13", status="pending")],
                           [bal("499900", 658.68)], date(2026, 12, 2))
    assert [c["id"] for c in found] == ["bank-unmatched", "documents-pending"]


def test_unmatched_bank_line_with_matching_document_is_only_info():
    bank_rows = [
        bank("2026-12-01", -658.68, "Betaling met debetkaart", status="unmatched"),
        bank("2026-11-30", -12.0, "Mystery", status="unmatched"),
    ]
    docs = [inv("BANDENCONCURRENT bv", 658.68, "2026-12-01", status="pending"),
            inv("Far away", 12.0, "2026-09-01", status="pending")]
    found = {c["id"]: c for c in checks.unmatched_bank_lines(bank_rows, docs)}
    assert found["bank-unmatched"]["amount"] == -12.0  # the September document is too far away
    waiting = found["bank-unmatched-has-document"]
    assert waiting["level"] == "info"
    assert waiting["items"][0]["text"].startswith("Probably BANDENCONCURRENT bv (document of 2026-12-01)")


def test_same_document_twice_is_not_a_duplicate():
    a, b = inv("Monizze", 183.72, "2026-02-01"), inv("Monizze", 183.72, "2026-02-01")
    a["id"] = b["id"] = "doc-1"
    assert checks.duplicate_invoices([a, b]) == []
    b["id"] = "doc-2"
    assert len(checks.duplicate_invoices([a, b])) == 1


def test_duplicate_booked_twice_with_reformatted_reference():
    a = inv("Monizze", 183.72, "2026-02-01", status="open")
    b = inv("Monizze", 183.72, "2026-02-01", status="overdue")
    a["reference"], b["reference"] = "IM2026034159696", "IM 2026/03/4159696"
    found = checks.duplicate_invoices([a, b])[0]
    assert found["title"] == "1 purchase invoice booked twice"
    assert "same invoice number, all booked" in found["items"][0]["text"]
    b["status"] = "pending"
    found = checks.duplicate_invoices([a, b])[0]
    assert "possibly" in found["title"] and "not all booked" in found["items"][0]["text"]


def test_mail_lines_are_concrete():
    a = inv("Druk & Zo", 214.75, "2026-10-16", status="open")
    b = inv("Druk & Zo", 214.75, "2026-10-16", status="overdue")
    a["reference"], b["reference"] = "DZ 2026/118", "DZ2026118"
    mail = checks.duplicate_invoices([a, b])[0]["mail"]
    assert mail["items"] == ["Druk & Zo DZ 2026/118 / DZ2026118 (16/10/26, € 214,75)"]
    assert checks.eur(-1234.5) == "-€ 1.234,50"
    # Fresh unbooked documents are nothing to mail about yet.
    pending = checks.pending_documents([inv("Woest", 88.0, "2026-11-30", status="pending")], date(2026, 12, 5))
    assert pending[0]["mail"] is None


def test_mail_shows_a_few_and_sums_the_rest():
    rows = [inv(f"Shop {i}", 10.0 * (i + 1), "2026-01-05") for i in range(6)]
    mail = checks.old_unpaid_invoices(rows, date(2026, 12, 5))[0]["mail"]
    assert len(mail["items"]) == 4 and mail["items"][0].startswith("Shop 5 r (5/1/26, € 60,00)")
    assert mail["items"][-1] == "and 3 more (€ 60,00)"


def _q(q, amount, *, status="filed", due="2026-04-20", settled=None, unbooked=(0, 0.0, 0.0)):
    n, total, vat = unbooked
    return {"quarter": q, "label": f"Q{q} 2026", "end": f"2026-0{3 * q}-30" if q < 4 else "2026-12-31",
            "amount": amount, "status": status, "due": due, "settled": settled, "fromReturn": status == "filed",
            "unbooked": {"count": n, "total": total, "vat": vat}}


def test_vat_checks_unpaid_unfiled_refund_and_unbooked():
    today = date(2026, 12, 7)
    quarters = [
        _q(4, -50.0, status="running", due="2027-01-20", unbooked=(2, 121.0, 21.0)),
        _q(3, -1240.0, status="to file", due="2026-10-20"),
        _q(2, 310.0, due="2026-07-20"),
        _q(1, -800.0, due="2026-04-20", settled={"date": "2026-04-18", "amount": -800.0}),
    ]
    found = {c["id"]: c for c in checks.vat_checks(quarters, today)}
    assert set(found) == {"vat-unpaid", "vat-unfiled", "vat-refund", "vat-unbooked"}
    assert found["vat-unpaid"]["level"] == "action"
    assert found["vat-unpaid"]["amount"] == 1240.0
    assert "Q3 2026" in found["vat-unpaid"]["title"]
    assert found["vat-unfiled"]["level"] == "action"
    assert found["vat-refund"]["amount"] == 310.0
    assert found["vat-unbooked"]["amount"] == 21.0
    assert found["vat-unpaid"]["mail"]["items"]


def test_vat_checks_quiet_when_all_settled_or_not_due():
    today = date(2026, 12, 7)
    quarters = [
        _q(4, -50.0, status="running", due="2027-01-20"),
        _q(3, -1240.0, due="2026-10-20", settled={"date": "2026-10-19", "amount": -1240.0}),
        _q(2, 310.0, due="2026-10-20"),  # refund: not late yet
    ]
    assert checks.vat_checks(quarters, today) == []
