# Bank

Your KBC accounts as income and spending, at `private.learnfromdata.ai/bank/` (admins only: the
page and the app both sit behind `/_check`).

- **Accounts**: every account the KBC login gives, with its balance; click one to see only that
  account, or **All accounts** for the total.
- **Income, spending, net** for a period (this month, 3 months, this year, 12 months, last year, all),
  with the average per month and how much of the income was kept.
- **Per month**: income and spending side by side; **Balance**: day by day, worked back from today's
  balance through the transactions.
- **By category**: spending and income, each category opening into who it went to (or came from).
- **Per month and category**: the same as a table, with the totals and the net per month.
- **Transactions**: every one, filtered by in/out, category or a search. Tap a category to put a
  counterparty in another one (or a new one): it holds for every transaction with them, past and future.

Money between your own accounts (the other side's account number is one of yours) is left out of
income and spending, and shown on its own. Pending transactions are listed but not counted.

## How it reads the bank

KBC lets only licensed providers read accounts (PSD2), so the app goes through
[Enable Banking](https://enablebanking.com), whose production API is free for a private person
reading their own accounts ("restricted mode": only the accounts linked in its Control Panel).

1. **Log in at the bank** (`POST /api/link`): Enable Banking gives a KBC address; you log in there
   with itsme or the KBC app and come back at `/bank/app/callback` with a code, which becomes a
   session valid for up to 180 days (KBC's own limit, from `GET /aspsps`). The first read then takes
   as much history as KBC gives (`strategy=longest`).
2. **Reads**: on the schedule at 6:30, 11:30, 16:30 and 21:30 Belgian time without you (KBC allows
   about four unattended reads per account a day; `sync.due` never does more), and whenever you open
   the page or tap ↻, as a read you asked for (the browser's IP address and user agent go along as
   PSU headers, so it doesn't count against that limit), at most every 10 minutes.
   Each read takes the balances and the transactions since 5 days before the last booked one.
3. Two weeks before the login ends the page says so; after it ends the numbers stay, and **Log in
   again** carries the history over to the new session (accounts are matched on their number).

Categories come from word rules in `app/categories.py` (Belgian shops, utilities, salary, …) and your
own choices (`rules` table), which win. No AI is involved.

```
app/enablebanking.py   the API client: JWT (RS256, kid = app id), /aspsps, /auth, /sessions, /accounts/...
app/sync.py            balances and transactions into the store; the schedule and its limits
app/store.py           SQLite at BANK_DB: links, accounts, balances, transactions, rules, fetches
app/categories.py      what a transaction is for
app/reports.py         totals, per month, per category, per account; the balance day by day
app/main.py            FastAPI; the gate; the schedule runs in the same process
app/static/            the page: plain HTML/JS, charts drawn as SVG
app/demo.py            made-up accounts for `make demo`
```

## Setup

1. **Enable Banking**: sign in at [enablebanking.com](https://enablebanking.com/sign-in) (a link by
   email). Under Applications, register a **Production** app with:
   - the certificate `bank-public.crt` (made with the private key, see below),
   - redirect URL `https://private.learnfromdata.ai/bank/app/callback`,
   - any privacy and terms URLs (not checked for an app restricted to linked accounts).

   Then **Activate by linking accounts**: log in at KBC once there. Copy the application id.
2. **Railway** (`learnfromdata` project, service `private-bank`, root `/private/bank`, watch
   `/private/bank/**`, no public domain, a volume on `/data`): `PRIVATE_GATE_SECRET` (the same as on
   `learnfromdata-web`), `ENABLEBANKING_APP_ID`, `ENABLEBANKING_PRIVATE_KEY` (the PEM).
3. Open `private.learnfromdata.ai/bank/` and **Log in at the bank**.

Making the key and certificate:

```bash
openssl genrsa -out bank-private.pem 4096
openssl req -new -x509 -days 3650 -key bank-private.pem -out bank-public.crt -subj "/CN=learnfromdata bank"
```

## Run locally

```bash
make install
make demo     # http://127.0.0.1:8010, made-up accounts
make test
```

With `ENABLEBANKING_APP_ID` and `ENABLEBANKING_PRIVATE_KEY` in `.env`, `make run` reads the real
bank, but KBC sends you back to the redirect URL registered online, not to localhost.

## Limitations

- KBC credit cards are not available through PSD2.
- How far back the first read goes is up to KBC (often all of it right after the login, later only 90 days).
- Amounts in other currencies are listed but left out of the balance total.
- The stored transactions are not encrypted on the volume; the service has no public domain and
  answers only nginx with the gate secret.
