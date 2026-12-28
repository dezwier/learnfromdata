# Accounting (Yuki, Exact Online)

A web app on top of your bookkeeping platform, at `private.learnfromdata.ai/accounting/` (short
link `learnfromdata.ai/accounting`). Supported: [Yuki](https://www.yuki.be) and
[Exact Online](https://www.exact.com) (Belgium and the Netherlands).

## Who sees what

- **Visitors** (not logged in) see **Atelier Noord BV**, a fictional company (`app/demo.py`), with a
  banner to log in and connect their own books. Every page and check runs on it as on real books.
- **Signed in** (any Google account): **Connect your books** offers
  - **Yuki**: an access key (Yuki → Settings → Integrations → Webservices), the country and the access:
    **Read only** or **Read and upload**. The key is checked with a read-only call first.
  - **Exact Online**: sign in on Exact's own site (OAuth); read only.

  The key or tokens are stored encrypted (`app/connections.py`, Fernet with `ACCOUNTING_SECRET`,
  SQLite at `ACCOUNTING_DB`) and never sent back to the browser. The header button names the
  connected platform and offers Disconnect (deletes what is stored); to switch, disconnect and
  connect again.
- **Locally** (no gate secret) the app is single-user on `YUKI_ACCESS_KEY` from `.env`.

Cached data is kept per user and connection, so nobody ever sees another user's numbers.
The books are read once a day: the first look of the day fetches from Yuki or Exact, after that the
answers are reused until the next day or until ↻ Reload in Settings (Yuki allows 1000 calls a day per domain,
shared with every program connected to it). They are kept encrypted on the volume (`app/books_cache.py`),
so a deploy doesn't read everything again, and when the platform refuses (a daily limit, an outage) the app
shows the last answers with a note saying from when, instead of an error.

Billing: `lfd-billing` ([`shared/billing/`](../../shared/billing/SPEC.md), Stripe) is built in but off, so
everything is free.

## Features

Four views, each for a selectable year:

1. **Results**: income, expenses and result; expenses grouped into categories (director pay, company car, taxes, …); a year-by-year table where each category expands into its accounts. Classes 69/79 (dividends, carried-over profit) are left out. Under the figures, **VAT per quarter** (a tax like the corporate tax, but not part of the result): Q1 to Q4 with what is to pay or comes back, the due date (Belgium: the 20th of the next month; the Netherlands: that month's end), whether the return is filed (Yuki's VAT service) and when it was paid or refunded (`app/vat.py`). Read from the bookings: Yuki's 494xxx VAT accounts and its Btw-aangifte bookings, else 411000/451000. (It was its own tab; old `#vat` links open Results.)
2. **Bank**: bank balance, rekening courant, and every bank line labelled *matched to invoice*, *booked directly* or *unmatched* (parked on 499900 Rekening onbekend / 499700 Vraagposten). A payment shows its invoice (**View**) when one of the same customer or supplier and amount fits (Yuki's payments don't name the invoice).
3. **Invoices**: sales and purchase invoices with status *paid*, *unpaid*, *partly paid*, *overdue* or *not booked yet*; **View** shows the invoice's own file in a drawer (from the right; from the bottom on a phone), every page rendered as an image by `app/preview.py` so phones show all pages too, with **Open file** for the original (PDF, photo or e-invoice XML): from Yuki's archive, or the document attached to the entry in Exact Online (the demo company shows a made-up one).
4. **Checks**: things that look wrong or need action, found by rules (`app/checks.py`), grouped by who has to act:
   - **For you**: only the director can do these: pay, decide or say what something is. Missing standing-order months (e.g. rent), bank lines nobody knows, VAT not paid by its due date, net salary booked but not paid out. Each offers answers (**Paid already**, **Ask to book as a debt**, **Say what it is**, **Cancel the payslips**); an answered item moves to the accountant's group as a mail point.
   - **For your accountant**: bookings to fix: duplicate purchase invoices, credit notes that cancel an open invoice of the same supplier (same amount; names may only share their first word, e.g. Xerius Sociaal Verzekeringsfonds and Xerius Ondernemingsloket) but aren't linked to it (one point per pair, left out of the next two), supplier invoices still open after 60 days, credit notes not offset, documents not booked after 21 days, VAT returns not booked, unusual balances (unknown account, suppliers in your favour, customers who paid too much, salary without a payslip), plus the AI's questions. Tick what goes in **Mail accountant**; copying or opening the mail marks those items as mailed (with the date) and unticks them.
   - **Good to know** (collapsed): documents waiting to be booked, a bank line with a matching document, tax and dividend still to pay, a late VAT refund, receipts that would lower the VAT.

   **Every point is concrete**: a supplier, a document, a date and an amount, never only an account total. The checks read every booking line since the company's start (one call per year, cached), and a line without a document is a payment:
   - an open invoice with a payment of exactly its amount (same supplier, or a name with the same first word; paid invoices claim their payment first) is **paid but not linked**: for the accountant, with the payment's date;
   - an old open invoice with no such payment is for you: **Paid privately** or **I don't know**;
   - a supplier account in your favour is explained supplier by supplier: payments under one name and invoices under another (Tesla Polska / TESLA POLAND Sp. z o.o.), a payment of exactly another supplier's open invoice (**booked on the wrong supplier**), and what is left: **paid without an invoice** (for you; payments that came back, or whose document waits to be booked, don't count). Customers the same way;
   - the unknown account (499) lists its bookings since it was last at 0, other than the bank lines shown already;
   - net salary is compared per month: payslip against what was paid out.

   Each invoice shows up in one check only. A platform that can't give the booking lines gets a total per account instead.

   Every item has a key that stays the same while the problem lasts, so what was mailed or answered is remembered: on the server per user and company (`check_state` in `ACCOUNTING_DB`) for someone signed in, until the page reloads for a visitor. A fixed problem disappears by itself. The badge counts the cards for you plus the accountant's cards with points not mailed yet. Items about invoices open them in the drawer; duplicates side by side (**Compare**).

### AI help (opt-in)

Off until a connected user turns on **AI help** under **Books** (signed-in users can try it on the
demo company; visitors never get it). It suggests and explains; every number shown still comes
from the books and `reports.py` / `checks.py`. `app/ai.py`, through the shared `lfd-llm` (OpenAI):

| Where | What | Feature in the usage charts |
| --- | --- | --- |
| Upload | reads each receipt (photo, PDF or XML e-invoice; several at once, one by one) and fills in its amount and note | `accounting_receipt` |
| Bank → **Suggest with AI** | what each unmatched bank line probably is: an open invoice or an account (only real ones are kept) | `accounting_bank_match` |
| Checks → bank lines nobody knows → **Suggest with AI** | the same suggestions as on Bank, on the line itself; **Use this** makes it your answer | `accounting_bank_match` |
| Checks → duplicates → **Check with AI** | reads the copies (first page each) and says whether they are the same invoice or two different ones | `accounting_duplicates` |
| Checks → **Review bookings with AI** | reads the year's cost and asset bookings (one row per supplier and account) and flags those on an odd account or that look private, as questions for the accountant (unticked; no tax advice). The last review per year is kept (`check_reviews`) | `accounting_review` |
| Checks → Mail → **Write with AI** | the mail to the accountant from the ticked points, in Dutch, French or English | `accounting_mail` |
| **Ask** (floating button, opens a drawer) | questions about the books, answered from the figures the app computed; conversations are saved in the browser only (localStorage, per user and company), never on the server | `accounting_question` |
| Books → **Map your Dutch chart of accounts** | proposes a role per account; once saved, the reports use it (`app/chartmap.py`) | `accounting_chart_map` |

What is sent: the receipt, or the figures a feature needs (no access keys, no emails: usage rows
name the user by a hash). Each call is recorded in `llm_usage.db` next to `ACCOUNTING_DB`; the
learnfromdata usage page reads it at `/api/v1/internal/llm-usage` over Railway's private network
(`LFD_USAGE_KEY` and the gate). Railway variables: `OPENAI_API_KEY`, `LFD_USAGE_KEY`, optional
`OPENAI_MODEL` and `LLM_DAILY_LIMIT_USD` ([`shared/llm/SPEC.md`](../../shared/llm/SPEC.md)).

**Dutch charts (RGS)**: the reports read meaning from Belgian account numbers. A confirmed mapping
gives each account a role; `MappedLedger` then reports it under a Belgian-style code
(`<prefix>~<own code>`), so every report and check works unchanged, and responses show the
account's own code again.

The app only reads, with one exception: for Yuki connections set to **Read and upload**, **Upload**
sends a purchase document to Yuki with a payment method such as "Privé betaald (onkosten nota)".
Its **Purchase / Sales** switch sends an invoice you sent a customer to the sales folder instead (no
payment method; AI help reads the customer instead of the supplier).
**Upload invoice** on a payment nobody booked yet (a bank line, a supplier paid without an invoice, a
booking on the unknown account) uploads the same way, with the payment's amount and a note on it.
**Link invoice** picks one already in the books instead (not booked yet, or booked and still open;
same amount and nearest date first), and **That's the one** confirms a document the app suggests;
these change nothing in the books. On the Bank page, tapping an "Unmatched" status opens the same
choice (link one, or upload it). On the Invoices page, tapping the status of an unpaid or unbooked
supplier invoice does the same from the other side: it asks which bank payment paid it, or whether
it was paid privately, from the company cash or with the company credit card (one card each on
Checks, with its own line in the mail; old open invoices on Checks ask the same). The links are kept per person
on the server (every device sees them) until the books have the link themselves: once the invoice
is paid or the bank line booked in Yuki, Yuki wins and the link is deleted. Either way the app
remembers the match for you: the Bank page shows the line as "Matched by you" with the
invoice, and Checks lists it under "matched by you, not booked yet" until the accountant books it.
Tapping "Matched by you", "Linked by you" or a way of paying undoes it, after asking. Rows change in
place: the page does not load again.
On an invoice, that window can also drop it: it doesn't belong in the books (not for the company, a
copy, a mistake), and your accountant removes it; once Yuki no longer has it, the drop goes too.
A booked invoice can be marked as in the wrong currency (108 zloty booked as € 108): you give its
currency (tap Paid on a paid one: the difference then goes on your current account), it gets
its own point on Checks and in the mail, and it goes once the booking on the
supplier account differs from the invoice's own amount. Invoices then shows the booked euro amount,
with the amount on the invoice under it (Yuki's documents carry no currency).
With what you added on, a marked invoice counts at the ECB rate of its date (frankfurter.dev):
Results gets a "Wrong currency" category taking off the difference, Invoices shows the converted
amount and Unpaid to suppliers counts it, and for a paid one the difference comes off your current account.
On a bank line, the same window can also say it wasn't for the company (a private payment from the
company's account): your accountant books it on your current account.

All of this is what you added: kept per person, not in the books yet. On Results, Bank and Invoices a switch
shows the numbers **with what you added** or **as booked**: Results counts the invoices you handled
that are not booked yet and leaves out the booked ones you dropped (one expense category each, each at its total less the VAT: type the VAT, or let
the AI read it, in the invoice's drawer; without it the whole total counts), the current account
(RC) moves by the invoices you paid privately and the private payments from the company, and the
bank lines you handled leave Unmatched, and the supplier invoices you linked or said how they were paid
leave "Unpaid to suppliers" (the ones you dropped are not counted at all). On Checks, "What you said" comes first, and its points lead
the mail to your accountant.
It assumes a Belgian chart of accounts (PCMN): Dutch charts (RGS) number accounts differently, so
categories and balance checks need a mapping before they make sense there (AI help proposes one).

## How it works

```
platform API ──> adapter ──> neutral shapes (app/ledger.py) ──> reports, checks, pages
   Yuki SOAP      app/yuki.py   YukiLedger
   Exact REST     app/exact.py  ExactLedger
   (made up)      app/demo.py   DemoLedger
```

- `app/ledger.py`: the neutral shapes every adapter returns (companies, balances, booking lines,
  invoices, open items) and the `Ledger` interface. Adding a platform means one new adapter.
- `app/yuki.py`: a thin SOAP client (`Accounting`, `AccountingInfo`, `Archive`) and `YukiLedger`.
  It re-authenticates when Yuki reports an expired session, and refuses every write except
  `UploadDocumentWithData` (and that one only with upload access).
- `app/exact.py`: OAuth (authorization code; 10-minute access tokens, single-use refresh tokens that
  are saved back after every refresh), one call at a time as Exact requires, OData paging, and
  `ExactLedger`. Balances come from `ReportingBalance` (periods of the year up to the date, period 0
  being the opening balance); booking lines from the bulk `TransactionLines`; invoices from sales and
  purchase entries; open items from the receivables and payables lists, linked by journal and entry number.
- `app/reports.py`, `app/checks.py`: pure functions over the neutral shapes.
- `app/main.py`: FastAPI endpoints, the per-user connection and the Exact Online sign-in.
- `app/static/`: a plain HTML/JS front end with no build step.

## Setup

```bash
make install        # creates .venv and .env
# edit .env and set YUKI_ACCESS_KEY (and YUKI_REGION=be or nl)
make run            # http://127.0.0.1:8000
make test
```

## Limitations

- Exact Online is read only (no uploads yet), assumes calendar-month periods, and shows credit notes
  in the open items as positive amounts. A refresh token expires after 30 days without use: the user
  then disconnects and connects again.
- Exact Online approves each app before other companies can connect; until then only the Exact
  account that registered the app can sign in.
- No login of its own. Online it runs as a Railway service without a public domain; the website's
  nginx asks `private/auth` who is signed in (`/_who`, never blocks) and passes the email as
  `X-User-Email` together with the gate secret. A browser cannot set that header itself.

## Railway settings

`private-accounting` needs `PRIVATE_GATE_SECRET`, `ACCOUNTING_SECRET` (a Fernet key) and a volume on
`/data`. Without `ACCOUNTING_SECRET`, the demo works but nobody can connect.

For Exact Online, register an app per country in the Exact App Center (apps.exactonline.com) with
redirect URI `https://private.learnfromdata.ai/accounting/app/exact/callback`, then set
`EXACT_BE_CLIENT_ID` and `EXACT_BE_CLIENT_SECRET` (and `EXACT_NL_…` for the Netherlands). A country
appears in the Connect dialog once its pair is set.
