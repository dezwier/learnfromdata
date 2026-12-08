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
    assert [i["text"] for i in old[0]["items"]] == ["Monizze · r", "Monizze · r", "TESLA POLAND · r"]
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
    assert found["balance-4400-debit"]["owner"] == "accountant" and found["balance-4400-debit"]["amount"] == 1475.49
    assert found["balance-4550-credit"]["owner"] == "you" and found["balance-4550-credit"]["answers"][0]["id"] == "cancel"
    assert found["balance-4700-credit"]["owner"] == "info"
    # Net salary account in the company's favour: salary paid without a payslip.
    overpaid = checks.balance_checks([bal("455000", 3506.56)])
    assert [(c["id"], c["owner"], c["amount"]) for c in overpaid] == [("balance-4550-debit", "accountant", 3506.56)]
    assert checks.balance_checks([bal("440000", -7000)]) == []


def test_run_all_groups_by_owner_and_dedupes_unknown_account():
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
    assert waiting["owner"] == "info"
    assert found["bank-unmatched"]["owner"] == "you" and found["bank-unmatched"]["ai"] == "bank"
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
    found = checks.duplicate_invoices([a, b])[0]
    assert found["mailLine"] == "In twice, could you remove one copy:"
    assert [i["mail"] for i in found["items"]] == ["Druk & Zo DZ 2026/118 / DZ2026118 (16/10/26, € 214,75)"]
    assert checks.eur(-1234.5) == "-€ 1.234,50"
    # Fresh unbooked documents are only good to know; after three weeks they are for the accountant.
    rows = [inv("Woest", 88.0, "2026-11-30", status="pending"), inv("Old", 9.0, "2026-10-01", status="pending")]
    pending = {c["id"]: c for c in checks.pending_documents(rows, date(2026, 12, 5))}
    assert pending["documents-pending"]["owner"] == "info" and pending["documents-pending"]["mailLine"] is None
    assert pending["documents-pending-old"]["owner"] == "accountant"
    assert [i["text"] for i in pending["documents-pending-old"]["items"]] == ["Old"]


def test_old_open_invoices_are_one_point_each_largest_first():
    rows = [inv(f"Shop {i}", 10.0 * (i + 1), "2026-01-05") for i in range(6)]
    found = checks.old_unpaid_invoices(rows, date(2026, 12, 5))[0]
    assert len(found["items"]) == 6 and found["items"][0]["mail"] == "Shop 5 r (5/1/26, € 60,00)"


def test_item_keys_stay_while_the_problem_lasts():
    rows = [bank(f"2026-{m:02d}-01", -305.0, RENT) for m in (1, 2, 3, 5, 6)]
    first = checks.missing_standing_orders(rows)[0]["items"][0]["key"]
    rows.append(bank("2026-07-01", -305.0, RENT))  # a later month: April is still the same item
    assert checks.missing_standing_orders(rows)[0]["items"][0]["key"] == first
    a = checks.balance_checks([bal("499900", 10.0)], date(2026, 12, 1))[0]["items"][0]["key"]
    b = checks.balance_checks([bal("499900", 99.0)], date(2026, 12, 7))[0]["items"][0]["key"]
    assert a == b  # the amount moved, the problem is the same
    assert checks.balance_checks([bal("499900", 10.0)], date(2025, 12, 31))[0]["items"][0]["key"] != a


def test_booking_groups_and_review_check():
    lines = [{"account": "616000", "date": "2026-10-30", "amount": 1569.42, "contact": "Coolblue", "description": "MacBook"},
             {"account": "616000", "date": "2026-01-02", "amount": 75.0, "contact": "Telco One", "description": "Abo"},
             {"account": "616000", "date": "2026-02-02", "amount": 75.0, "contact": "Telco One", "description": "Abo"},
             {"account": "550000", "date": "2026-01-02", "amount": -75.0, "contact": "Telco One", "description": "Abo"}]
    names = {"616000": "Telefoon", "240000": "Computers"}
    groups = checks.booking_groups(lines, names)
    assert [(g["who"], g["count"], g["total"]) for g in groups] == [("Coolblue", 1, 1569.42), ("Telco One", 2, 150.0)]
    flags = [{"key": groups[0]["key"], "suggest": "240000", "why": "A laptop is equipment.", "confidence": "high"}]
    (check,) = checks.review_check(flags, groups, names)
    assert check["kind"] == "question" and check["items"][0]["confidence"] == "high"
    assert check["items"][0]["mail"].startswith("Coolblue: 1 booking on 616000 Telefoon (€ 1.569,42), should it be 240000 Computers?")
    assert checks.review_check([], groups, names) == []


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
    assert found["vat-unpaid"]["owner"] == "you" and found["vat-unpaid"]["answers"][0]["id"] == "paid"
    assert found["vat-unpaid"]["amount"] == 1240.0
    assert "Q3 2026" in found["vat-unpaid"]["title"]
    assert found["vat-unfiled"]["owner"] == "accountant"
    assert found["vat-refund"]["amount"] == 310.0
    assert found["vat-unbooked"]["amount"] == 21.0
    assert found["vat-unpaid"]["items"][0]["mail"] == "VAT Q3 2026, due 20 Oct 2026 (€ 1.240,00)"


def test_vat_checks_quiet_when_all_settled_or_not_due():
    today = date(2026, 12, 7)
    quarters = [
        _q(4, -50.0, status="running", due="2027-01-20"),
        _q(3, -1240.0, due="2026-10-20", settled={"date": "2026-10-19", "amount": -1240.0}),
        _q(2, 310.0, due="2026-10-20"),  # refund: not late yet
    ]
    assert checks.vat_checks(quarters, today) == []


def test_credit_note_that_cancels_an_invoice_is_one_point():
    inv_a = inv("Xerius Sociaal Verzekeringsfonds", 1785.86, "2026-04-27")
    inv_b = inv("Xerius Sociaal Verzekeringsfonds", 1188.30, "2026-08-03")
    cn_a = inv("Xerius Ondernemingsloket", -1785.86, "2026-12-02", status="open")
    cn_b = inv("Xerius Ondernemingsloket", -1188.30, "2026-12-02", status="open")
    other = inv("Telenet", 74.49, "2026-01-12")  # old and open, no credit note
    stray = inv("Xerox Belgium", -1188.30, "2026-12-01", status="open")  # same amount, other supplier
    for i, r in enumerate((inv_a, inv_b, cn_a, cn_b, other, stray)):
        r["id"], r["reference"], r["file"] = f"doc-{i}", f"R{i}", f"f{i}"
    rows = [inv_a, inv_b, cn_a, cn_b, other, stray]
    pairs = checks.credit_note_pairs(rows)
    assert [(i["id"], c["id"]) for i, c in pairs] == [("doc-0", "doc-2"), ("doc-1", "doc-3")]
    found = {c["id"]: c for c in checks.run_all([], rows, [], date(2026, 12, 8))}
    paired = found["invoice-credit-pairs"]
    assert paired["owner"] == "accountant" and paired["amount"] == 2974.16 and len(paired["items"]) == 2
    assert paired["items"][0]["mail"] == ("credit note Xerius Ondernemingsloket R2 (2/12/26, -€ 1.785,86) cancels "
                                          "invoice Xerius Sociaal Verzekeringsfonds R0 (27/4/26, € 1.785,86)")
    # Both documents open in the drawer, one after the other (not as copies to compare).
    assert [d["file"] for d in paired["items"][0]["docs"]] == ["f0", "f2"] and "compare" not in paired["items"][0]
    assert [i["text"] for i in found["invoice-old-open"]["items"]] == ["Telenet · R4"]
    assert [i["amount"] for i in found["invoice-credit-notes"]["items"]] == [-1188.30]  # only the stray one


# -- line by line ---------------------------------------------------------------------------
def line(account, day, amount, contact="", document="", description="", entry=""):
    return {"account": account, "date": day, "amount": amount, "contact": contact, "document": document,
            "description": description, "entry": entry}


def doc(contact, amount, day, status="overdue", i=0, kind="purchase"):
    r = inv(contact, amount, day, status=status, open_=0 if status == "paid" else amount, kind=kind)
    r["id"] = r["file"] = f"d{i}"
    r["reference"] = f"R{i}"
    return r


def test_paid_invoices_claim_their_payment_before_an_older_open_one():
    oct_ = doc("Kantoren Zuid", 1437.5, "2026-10-02", i=1)
    nov = doc("Kantoren Zuid", 1437.5, "2026-11-02", status="paid", i=2)
    lines = [line("440000", "2026-11-04", 1437.5, "Kantoren Zuid")]
    matched, taken = checks.match_payments(lines, [oct_, nov], "purchase")
    assert matched == [] and len(taken) == 1  # October stays unpaid: November's payment is November's
    tesla = doc("TESLA POLAND Sp. z o.o.", 95.19, "2026-01-02", i=3)
    pay = line("440000", "2026-01-06", 95.19, "Tesla Polska")
    (match,), _ = checks.match_payments([pay], [tesla], "purchase")
    assert match == (tesla, pay)
    old = line("440000", "2025-12-01", 95.19, "Tesla Polska")  # before the invoice: not its payment
    assert checks.match_payments([old], [tesla], "purchase")[0] == []


def test_supplier_accounts_are_explained_one_by_one():
    rows = [doc("TESLA POLAND Sp. z o.o.", 300.0, "2026-01-02", i=1), doc("LRS Insurance", 112.17, "2026-10-02", i=2),
            doc("XERIUS ONDERLINGE", 786.34, "2026-12-02", status="pending", i=3)]
    lines = [
        line("440000", "2026-01-02", -300.0, "TESLA POLAND Sp. z o.o.", "d1"),
        line("440000", "2026-01-06", 40.0, "Tesla Polska"), line("440000", "2026-01-07", 20.0, "Tesla"),
        line("440000", "2026-10-02", -112.17, "LRS Insurance", "d2"),
        line("440000", "2026-12-01", 3551.64, "Apidura"), line("440000", "2026-12-01", 112.17, "Apidura"),
        line("440000", "2026-09-30", 30.64, "KBC Verzekeringen"), line("440000", "2026-09-30", -30.64, "KBC Verzekeringen"),
        line("440000", "2026-12-02", 786.34, "Xerius Sociaal"),
    ]
    found, covered = checks.contact_checks(lines, rows, "purchase", [])
    by = {c["id"]: c for c in found}
    (twin,) = by["purchase-twins"]["items"]
    assert twin["text"] == "TESLA POLAND Sp. z o.o.: € 300,00 open · paid under Tesla Polska, Tesla: € 60,00"
    (moved,) = by["purchase-moved"]["items"]
    assert moved["mail"] == ("the payment of 1/12/26 € 112,17 booked on “Apidura” pays LRS Insurance R2 (2/10/26, € 112,17): "
                             "could you move it there")
    missing = by["purchase-no-invoice"]
    assert missing["owner"] == "you"
    # KBC's payment came back and Xerius' document waits to be booked: only Apidura is left.
    assert [i["mail"] for i in missing["items"]] == ["Apidura: 1/12/26 € 3.551,64"]
    assert covered == {id(rows[0]), id(rows[1])}


def test_unknown_account_shows_only_what_is_left_since_it_was_last_cleared():
    bank_rows = [{"date": "2026-12-03", "amount": -13.44, "status": "unmatched"}]
    lines = [line("499900", "2022-03-15", 18.6, description="Kaarten : Betaling · SHOP"),
             line("499900", "2022-12-31", -18.6, description="Saldo handmatig overgeboekt"),
             line("499900", "2026-11-20", 42.0, description="Overschrijving · MYSTERY"),
             line("499900", "2026-12-03", 13.44, description="Kaarten : Betaling · CAFE")]
    (found,) = checks.unknown_account_lines(lines, bank_rows)
    assert [i["date"] for i in found["items"]] == ["2026-11-20"]  # 2022 was cleared, the card payment is a bank line
    assert checks.unknown_account_lines(lines[:2], []) == []


def test_salary_per_month():
    lines = [line("455000", "2026-01-01", 2200.0), line("455000", "2026-01-31", -2200.0, document="p1"),
             line("455000", "2026-02-01", 2200.0), line("455000", "2026-02-28", -1500.0, document="p2"),
             line("455000", "2026-03-31", -1500.0, document="p3"), line("455000", "2026-03-31", 1500.0, document="p3x"),
             line("455000", "2026-04-01", 2200.0), line("455000", "2026-05-31", -900.0, document="p5"),
             line("455000", "2025-12-31", -93.44, document="old")]
    found = {c["id"]: c for c in checks.salary_months(lines, 2026)}
    assert [i["text"] for i in found["salary-paid-more"]["items"]] == [
        "Feb 2026: payslip € 1.500,00, paid € 2.200,00", "Apr 2026: payslip € 0,00, paid € 2.200,00"]
    assert [i["text"] for i in found["salary-not-paid"]["items"]] == [
        "May 2026: payslip € 900,00, paid € 0,00", "Before 2026: € 93,44 not paid out"]


def test_with_the_books_each_invoice_is_in_one_check_only():
    rows = [doc("LRS Insurance", 112.17, "2026-08-02", i=1), doc("Balan'z", 328.52, "2026-08-04", i=2),
            doc("Monizze", 183.72, "2026-02-01", i=3), doc("Monizze", 183.72, "2026-02-01", i=4)]
    history = [line("440000", "2026-12-01", 112.17, "Apidura")]
    found = {c["id"]: c for c in checks.run_all([], rows, [], date(2026, 12, 8), history=history)}
    assert [i["text"] for i in found["invoice-old-open"]["items"]] == ["Balan'z · R2"]
    assert found["invoice-old-open"]["owner"] == "you" and "purchase-moved" in found and "invoice-duplicates" in found


def test_uploaded_invoice_moves_its_payment_to_matched_by_you():
    rows = [dict(bank("2026-11-18", -68.4, "Betaling Bancontact · TANKSTATION E40", status="unmatched"), id="aaaaaaaaaaaa"),
            dict(bank("2026-11-09", -312.0, "Overschrijving · ONBEKEND 2291", status="unmatched"), id="bbbbbbbbbbbb"),
            dict(bank("2026-11-10", 50.0, "Storting", status="unmatched"), id="cccccccccccc")]
    up = inv("", 68.4, "2026-12-08", status="pending")
    up["file"] = up["id"] = "doc-9"
    found = checks.unmatched_bank_lines(rows) + checks.pending_documents([up], date(2026, 12, 8))
    items = {i["text"]: i for c in found for i in c["items"]}
    assert items["Betaling Bancontact · TANKSTATION E40"]["upload"] is True
    assert items["Storting"]["upload"] is False  # money in: no purchase invoice for it
    matches = {"bank:aaaaaaaaaaaa": {"fileName": "tank.jpg", "doc": "doc-9", "amount": 68.4, "date": "2026-12-08"}}
    after = {c["id"]: c for c in checks.apply_matches(found, matches)}
    assert [i["text"] for i in after["bank-unmatched"]["items"]] == ["Overschrijving · ONBEKEND 2291", "Storting"]
    assert after["bank-unmatched"]["amount"] == -262.0
    assert after["bank-unmatched"]["title"] == "2 bank lines nobody knows"
    one = {"bank:bbbbbbbbbbbb": {**matches["bank:aaaaaaaaaaaa"], "doc": ""}, **matches}
    assert checks.apply_matches(found, one)[0]["title"] == "1 bank line nobody knows"
    assert "documents-pending" not in after  # the upload is shown with its payment instead
    matched = after["matched-by-you"]
    assert matched["title"] == "1 payment you linked to an invoice"
    assert matched["owner"] == "accountant"
    (item,) = matched["items"]
    assert item["text"] == "Betaling Bancontact · TANKSTATION E40 → tank.jpg"
    assert item["docs"][0]["file"] == "doc-9" and item["line"] == "bank:aaaaaaaaaaaa"
    assert item["mail"].endswith("tank.jpg (uploaded 8/12/26)")
    assert checks.apply_matches(found, {}) == found


def test_a_match_for_a_payment_already_booked_shows_nothing():
    rows = [dict(bank("2026-11-18", -68.4, "Betaling", status="unmatched"), id="aaaaaaaaaaaa")]
    found = checks.unmatched_bank_lines(rows)
    stale = {"bank:dddddddddddd": {"fileName": "old.pdf", "doc": "", "amount": 9.0, "date": "2026-10-01"}}
    assert checks.apply_matches(found, stale) == found


def test_a_payment_linked_to_an_open_invoice_asks_to_link_them():
    rows = [dict(bank("2026-11-18", -95.19, "Overschrijving · TESLA", status="unmatched"), id="aaaaaaaaaaaa")]
    old = inv("TESLA POLAND", 95.19, "2026-01-02", status="overdue")
    old["file"] = old["id"] = "doc-7"
    found = checks.unmatched_bank_lines(rows) + checks.old_unpaid_invoices([old], date(2026, 12, 8))
    matches = {"bank:aaaaaaaaaaaa": {"fileName": "TESLA POLAND · r", "doc": "doc-7", "amount": 95.19,
                                     "date": "2026-12-08", "how": "invoice"}}
    after = {c["id"]: c for c in checks.apply_matches(found, matches)}
    assert set(after) == {"matched-by-you"}  # the open invoice is the matched point now
    (item,) = after["matched-by-you"]["items"]
    assert item["mail"] == "18/11/26 -€ 95,19 TESLA: the open invoice TESLA POLAND · r"
    assert item["docs"][0]["reference"].startswith("linked by you to the payment of 18/11/26 € 95,19")


def test_a_link_made_from_the_invoice_shows_its_kept_payment():
    old = inv("Apidura", 3551.64, "2026-03-01", status="overdue")
    old["file"] = old["id"] = "doc-8"
    found = checks.old_unpaid_invoices([old], date(2026, 12, 8))
    matches = {"bank:eeeeeeeeeeee": {"fileName": "Apidura · r", "doc": "doc-8", "amount": 3551.64, "date": "2026-12-08",
                                     "how": "invoice", "payment": {"date": "2026-03-05", "amount": -3551.64,
                                                                   "text": "Enkelvoudige overschrijving · APIDURA"}}}
    after = {c["id"]: c for c in checks.apply_matches(found, matches)}
    assert set(after) == {"matched-by-you"}
    assert after["matched-by-you"]["title"] == "1 payment you linked to an invoice"
    (item,) = after["matched-by-you"]["items"]
    assert item["text"] == "Enkelvoudige overschrijving · APIDURA → Apidura · r" and item["date"] == "2026-03-05"


def test_suggested_document_can_be_confirmed():
    rows = [dict(bank("2026-12-01", -658.68, "Betaling met debetkaart", status="unmatched"), id="aaaaaaaaaaaa")]
    doc = inv("BANDENCONCURRENT bv", 658.68, "2026-12-01", status="pending")
    doc["file"] = doc["id"] = "doc-3"
    (c,) = checks.unmatched_bank_lines(rows, [doc])
    (item,) = c["items"]
    assert item["suggested"] and item["line"] == "bank:aaaaaaaaaaaa" and item["docs"][0]["file"] == "doc-3"


def test_invoices_paid_another_way_get_a_card_each():
    a, b = inv("Coolblue", 99.0, "2026-05-01"), inv("Bol.com", 25.0, "2026-06-01")
    a["file"] = a["id"] = "doc-a"
    b["file"] = b["id"] = "doc-b"
    found = checks.old_unpaid_invoices([a, b], date(2026, 12, 8), searched=True)
    assert found[0]["items"][0]["invoice"]["id"] == "doc-a"
    assert [x["id"] for x in found[0]["answers"]] == ["ask"]  # how it was paid is asked per invoice
    matches = {
        "paid:aaaaaaaaaaaa": {"fileName": "Coolblue · r", "doc": "doc-a", "amount": 99.0, "date": "2026-12-08",
                              "how": "private", "payment": {"date": "2026-05-01", "amount": 99.0, "text": ""}},
        "paid:bbbbbbbbbbbb": {"fileName": "Bol.com · r", "doc": "doc-b", "amount": 25.0, "date": "2026-12-08",
                              "how": "cash", "payment": {"date": "2026-06-01", "amount": 25.0, "text": ""}},
    }
    after = {c["id"]: c for c in checks.apply_matches(found, matches)}
    assert set(after) == {"paid-private", "paid-cash"}
    assert after["paid-private"]["title"] == "1 invoice you paid privately"
    assert after["paid-private"]["mailLine"].startswith("I paid these invoices privately")
    assert after["paid-cash"]["items"][0]["mail"] == "Bol.com · r (1/6/26, € 25,00)"


def test_a_private_bank_line_is_its_own_point_first_in_the_mail():
    rows = [dict(bank("2026-11-18", -40.0, "Betaling · ZARA", status="unmatched"), id="aaaaaaaaaaaa"),
            dict(bank("2026-11-09", -312.0, "Overschrijving · ONBEKEND 2291", status="unmatched"), id="bbbbbbbbbbbb")]
    old = inv("TESLA POLAND", 95.19, "2026-01-02", status="overdue")
    found = checks.unmatched_bank_lines(rows) + checks.old_unpaid_invoices([old], date(2026, 12, 8))
    found.append(checks._check("vat-late", "accountant", "VAT", "t", 1.0, []))
    matches = {"bank:aaaaaaaaaaaa": {"fileName": "Not for the company", "doc": "", "amount": -40.0, "date": "2026-12-08",
                                     "how": "nobusiness", "payment": {"date": "2026-11-18", "amount": -40.0, "text": "ZARA"}}}
    after = checks.apply_matches(found, matches)
    ids = [c["id"] for c in after]
    assert ids.index("not-business") < ids.index("vat-late")  # what you said leads the accountant's points
    card = next(c for c in after if c["id"] == "not-business")
    assert card["title"] == "1 bank payment that wasn't for the company"
    (item,) = card["items"]
    assert item["line"] == "bank:aaaaaaaaaaaa" and not item.get("docs")
    assert [i["text"] for c in after if c["id"] == "bank-unmatched" for i in c["items"]] == ["Overschrijving · ONBEKEND 2291"]
