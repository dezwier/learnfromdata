# Accounting (Yuki MVP)

A small local web app on top of the [Yuki](https://www.yuki.be) SOAP web services.

## Features

Four views, each for a selectable year:

1. **Income & expenses**: income, expenses and result; expenses grouped into categories (director pay, company car, taxes, …); a year-by-year table where each category expands into its accounts. Classes 69/79 (dividends, carried-over profit) are left out.
2. **Bank**: bank balance, rekening courant, and every bank line labelled *matched to invoice*, *booked directly* or *unmatched* (parked on 499900 Rekening onbekend / 499700 Vraagposten).
3. **Invoices**: sales and purchase invoices with status *paid*, *unpaid*, *partly paid*, *overdue* or *not booked yet*.
4. **Checks**: things that look wrong or need action. It flags monthly standing orders with missing months (e.g. rent), unlinked bank lines, duplicate purchase invoices, supplier invoices still open after 60 days, credit notes not offset, documents not booked yet, and unusual balances (suppliers in your favour, unpaid net salary, withholding tax, dividend still to pay). The tab shows how many items need action.

The app only reads from Yuki, with one exception: **Upload receipt** sends a purchase document to Yuki, with a payment method such as "Privé betaald (onkosten nota)". It assumes a Belgian chart of accounts.

## Setup

```bash
make install        # creates .venv and .env
# edit .env and set YUKI_ACCESS_KEY (and YUKI_REGION=be or nl)
make run            # http://127.0.0.1:8000
make test
```

The access key stays on the server process; the browser only talks to the local app, which binds to `127.0.0.1`.

## How it works

- `app/yuki.py`: a thin SOAP client (`Accounting`, `AccountingInfo`, `Archive` services). It authenticates once, caches the session ID and re-authenticates when Yuki reports an expired session. Most Yuki results are untyped XML, so they are parsed into flat rows (`Contact.Name`, `Amount`, …).
- `app/checks.py`: the Checks tab, as pure functions over bank lines, invoices and balances.
- `app/reports.py`: pure functions for bank-line classification, monthly P&L and key balances (Belgian chart of accounts).
- `app/main.py`: FastAPI JSON endpoints plus the static UI.
- `app/static/`: a plain HTML/JS front end with no build step.

WSDLs: `https://api.yukiworks.be/ws/<Service>.asmx?WSDL`.

## Limitations

- Writes: the client refuses every Yuki operation that writes (`Upload*`, `Process*`, `Set*`, …) except `UploadDocumentWithData`. Yuki's API can set the payment method only when a document is uploaded, not on documents that are already in Yuki.
- Column names in the tables are whatever Yuki returns. Totals use the first column whose name looks like an open/outstanding amount.
- No login of its own. Online it runs as a private Railway service behind the `private/auth` login at `learnfromdata.ai/private/accounting/` (see `../README.md`); locally, keep it on 127.0.0.1.
