"""Made-up accounts and transactions, to work on the page without a bank (`make demo`, BANK_DEMO=1).
Never used online."""

from __future__ import annotations

import random
from datetime import date, timedelta

from . import store

CURRENT = "demo-current"
SAVINGS = "demo-savings"
CURRENT_IBAN = "BE68539007547034"
SAVINGS_IBAN = "BE71096123456769"


def _tx(uid: str, day: date, amount: float, who: str, text: str = "", iban: str = "", n: int = 0) -> dict:
    return {"id": f"{uid}:{day.isoformat()}-{n}", "day": day.isoformat(), "amount": round(amount, 2),
            "currency": "EUR", "status": "BOOK", "counterparty": who, "counterparty_iban": iban, "text": text,
            "kind": "", "raw": {}}


def seed(today: date | None = None) -> None:
    if store.links():
        return
    today = today or date.today()
    rnd = random.Random(7)
    store.save_link("demo-session", "KBC", "BE", (today + timedelta(days=150)).isoformat() + "T00:00:00+00:00", [
        {"uid": CURRENT, "iban": CURRENT_IBAN, "name": "Zichtrekening", "product": "KBC-Plusrekening",
         "currency": "EUR", "kind": "CACC"},
        {"uid": SAVINGS, "iban": SAVINGS_IBAN, "name": "Spaarrekening", "product": "KBC Start2Save",
         "currency": "EUR", "kind": "SVGS"},
    ])
    cur: list[dict] = []
    sav: list[dict] = []
    start = date(today.year - 1, 1, 1)
    d = start
    n = 0
    shops = [("Colruyt Gent", 35, 95), ("Delhaize Ledeberg", 15, 60), ("Aldi Gentbrugge", 20, 70),
             ("Lidl Merelbeke", 15, 55), ("Bakkerij Vandewalle", 4, 14)]
    eat = [("Deliveroo", 20, 45), ("Brasserie Pakhuis", 40, 110), ("Starbucks Gent Sint-Pieters", 4, 9),
           ("Panos Gent", 5, 12), ("Frituur Bij Filip", 9, 22)]
    move = [("NMBS/SNCB", 8, 30), ("De Lijn", 2.5, 5), ("Q8 Gentbrugge", 50, 85), ("Interparking Gent", 3, 14),
            ("Bolt.eu", 9, 24)]
    shop = [("Amazon EU", 15, 120), ("Bol.com", 12, 80), ("Decathlon Gent", 20, 140), ("IKEA Gent", 25, 260),
            ("Coolblue", 40, 400), ("Kruidvat", 6, 30)]
    while d <= today:
        n += 1
        if d.day == 1:
            cur.append(_tx(CURRENT, d, -1150, "Immo Vandersteen", "Huur appartement " + d.strftime("%m/%Y"),
                           "BE45363012345678", n))
        if d.day == 2:
            cur.append(_tx(CURRENT, d, -500, "", "Sparen", SAVINGS_IBAN, n))
            sav.append(_tx(SAVINGS, d, 500, "", "Sparen", CURRENT_IBAN, n))
        if d.day == 5:
            cur.append(_tx(CURRENT, d, -rnd.uniform(95, 140), "Engie", "Voorschot energie", "BE12000000000001", n))
            cur.append(_tx(CURRENT, d, -62.5, "Telenet", "Telenet One", "BE12000000000002", n + 1))
        if d.day == 8:
            cur.append(_tx(CURRENT, d, -17.99, "Netflix.com", "", "", n))
            cur.append(_tx(CURRENT, d, -11.99, "Spotify", "", "", n + 1))
        if d.day == 15:
            cur.append(_tx(CURRENT, d, -38.4, "AG Insurance", "Familiale verzekering", "BE12000000000003", n))
        if d.day == 25:
            bonus = 2900 if d.month == 12 else (1800 if d.month == 6 else 0)
            cur.append(_tx(CURRENT, d, 3420 + bonus, "Studio NV", "Loon " + d.strftime("%m/%Y"),
                           "BE12000000000004", n))
        if d.day == 28 and d.month in (1, 4, 7, 10):
            cur.append(_tx(CURRENT, d, 186, "Groeipakket Fons", "Kinderbijslag", "BE12000000000005", n))
        if d.day == 31 and d.month == 12:
            sav.append(_tx(SAVINGS, d, rnd.uniform(60, 90), "", "Basisrente en getrouwheidspremie", "", n))
        for pool, p in ((shops, 0.55), (eat, 0.3), (move, 0.35), (shop, 0.08)):
            if rnd.random() < p:
                who, lo, hi = rnd.choice(pool)
                cur.append(_tx(CURRENT, d, -rnd.uniform(lo, hi), who,
                               f"Betaling met debetkaart {who} {d.strftime('%d/%m')}", "", n + 7))
        if rnd.random() < 0.03:
            cur.append(_tx(CURRENT, d, -rnd.choice((50, 100)), "", "Geldopname aan automaat KBC Gent", "", n + 9))
        if rnd.random() < 0.02:
            cur.append(_tx(CURRENT, d, -rnd.uniform(15, 90), "Apotheek De Linde", "", "", n + 11))
        if rnd.random() < 0.015:
            cur.append(_tx(CURRENT, d, rnd.uniform(20, 120), "CM Gent", "Terugbetaling", "BE12000000000006", n + 13))
        if d.day == 20 and d.month == 3:
            cur.append(_tx(CURRENT, d, -rnd.uniform(800, 1400), "FOD Financien", "Personenbelasting",
                           "BE12000000000007", n))
        if d.day == 12 and d.month == 7:
            sav.append(_tx(SAVINGS, d, -2500, "", "Vakantie", CURRENT_IBAN, n))
            cur.append(_tx(CURRENT, d, 2500, "", "Vakantie", SAVINGS_IBAN, n))
            cur.append(_tx(CURRENT, d + timedelta(days=2), -1890, "Booking.com", "Hotel Lissabon", "", n + 1))
        d += timedelta(days=1)
    store.save_transactions(CURRENT, cur, first=True)
    store.save_transactions(SAVINGS, sav, first=True)
    # today's balances; the page works the history back from them
    store.save_balance(CURRENT, 2650.0, "CLBD", today.isoformat())
    store.save_balance(SAVINGS, 18000.0, "CLBD", today.isoformat())
    # a pending card payment
    store.save_transactions(CURRENT, [{"id": f"{CURRENT}:pending-1", "day": today.isoformat(), "amount": -23.45,
                                       "currency": "EUR", "status": "PDNG", "counterparty": "Colruyt Gent",
                                       "counterparty_iban": "", "text": "Betaling met debetkaart", "kind": "",
                                       "raw": {}}])
