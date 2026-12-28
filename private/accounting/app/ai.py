"""AI help (opt-in per connection): suggestions and explanations, never the numbers themselves.

Every number the app shows still comes from the books and the code in reports.py and checks.py.
The LLM (OpenAI through the shared lfd-llm) only reads receipts, suggests what an unmatched bank
line is, writes the mail to the accountant, answers questions from numbers the code computed,
proposes a category per account for Dutch charts of accounts, compares possible duplicate
invoices, and flags cost bookings on an account that looks odd (as questions, never as facts). Each call is recorded in
`lfd_llm_usage` (feature `accounting_*`), which the learnfromdata usage page charts.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from lfd_llm import LLM, LLMError, LLMUnavailable, UsageStore, usage_table
from sqlalchemy import MetaData, create_engine

from .chartmap import ROLES

FEATURE_RECEIPT = "accounting_receipt"
FEATURE_BANK = "accounting_bank_match"
FEATURE_MAIL = "accounting_mail"
FEATURE_QUESTION = "accounting_question"
FEATURE_CHART = "accounting_chart_map"
FEATURE_DUPLICATES = "accounting_duplicates"
FEATURE_REVIEW = "accounting_review"

MAX_BANK_LINES = 30
MAX_CANDIDATE_INVOICES = 150
MAX_ACCOUNTS = 400
CHART_BATCH = 120
MAX_QUESTION = 1000
MAX_HISTORY = 6
MAX_DUPLICATE_GROUPS = 10
MAX_REVIEW_FLAGS = 15
XML_CHARS = 20_000
PDF_PAGES = 2
PDF_SCALE = 1.6  # ~115 dpi: small print on a receipt stays readable
IMAGE_MAX_SIDE = 2000

__all__ = ["AIError", "AIUnavailable", "llm", "store", "user_ref"]


load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # locally: OPENAI_API_KEY


class AIError(RuntimeError):
    """The AI could not help with this; the message is shown to the user."""


class AIUnavailable(AIError):
    """No key, out of credit, or the daily limit is reached: try again later."""


def _usage_engine():
    db = Path(os.getenv("ACCOUNTING_DB", str(Path(__file__).resolve().parent.parent / "data" / "accounting.db")))
    path = db.parent / "llm_usage.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    usage_table(MetaData()).create(engine, checkfirst=True)
    return engine


store = UsageStore(_usage_engine())
llm = LLM.from_env("accounting", store=store)


def user_ref(email: str) -> str:
    """Usage rows name the user by a hash, not the email."""
    return hashlib.sha256(email.lower().encode()).hexdigest()[:16] if email else ""


def _json(prompt: str, *, feature: str, user: str, images=(), system: str | None = None,
          max_output_tokens: int = 4000) -> dict:
    try:
        result = llm.json(prompt, feature=feature, images=images, system=system, user_id=user or None,
                          max_output_tokens=max_output_tokens, reasoning="low")
    except LLMUnavailable as exc:
        raise AIUnavailable(f"AI help is not available right now ({exc})") from exc
    except LLMError as exc:
        raise AIError(f"The AI did not give a usable answer: {exc}") from exc
    return result.value if isinstance(result.value, dict) else {}


def _text(messages: list[dict], *, feature: str, user: str, max_output_tokens: int = 3000) -> str:
    try:
        result = llm.text(messages, feature=feature, user_id=user or None,
                          max_output_tokens=max_output_tokens, reasoning="low")
    except LLMUnavailable as exc:
        raise AIUnavailable(f"AI help is not available right now ({exc})") from exc
    except LLMError as exc:
        raise AIError(f"The AI did not answer: {exc}") from exc
    return result.value.strip()


def _num(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return round(float(str(value).replace("€", "").replace(" ", "").replace(",", ".")), 2)
    except ValueError:
        return None


def _day(value) -> str | None:
    text = str(value or "").strip()
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else None


# -- 1. receipts -----------------------------------------------------------------------------
RECEIPT_PROMPT = """Read this purchase invoice or receipt for a small Belgian or Dutch company.
Reply with JSON:
{"isInvoice": true if this is an invoice, receipt or credit note, else false,
 "supplier": the seller's name,
 "date": the invoice date as YYYY-MM-DD, or null,
 "invoiceNumber": the invoice or receipt number, or null,
 "total": the amount to pay including VAT, as a number (negative for a credit note), or null,
 "vat": the VAT amount as a number, or null,
 "currency": the ISO currency code, e.g. "EUR",
 "description": what was bought, in at most 8 words, in the document's language,
 "confidence": "high", "medium" or "low" for the total}
Never guess a number you cannot read: use null."""
# A sales invoice (the company sent it): the same answer, with the customer where the supplier goes.
SALES_PROMPT = (
    RECEIPT_PROMPT.replace("Read this purchase invoice or receipt for", "Read this sales invoice, sent to a customer by")
    .replace("the seller's name", "the customer's name (the buyer, not the company that sent the invoice)")
    .replace("what was bought", "what was sold")
)


def _pages(name: str, data: bytes) -> tuple[list[bytes], str]:
    """Images of the document, or its text for an XML e-invoice."""
    suffix = Path(name).suffix.lower()
    if suffix == ".xml":
        return [], data.decode("utf-8", errors="replace")[:XML_CHARS]
    if suffix == ".heic":
        raise AIError("AI can't read HEIC photos yet: choose JPEG or PNG, or enter the amount yourself")
    from PIL import Image, ImageOps

    images: list[Image.Image] = []
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as exc:
            raise AIError("This PDF could not be opened") from exc
        for i in range(min(len(pdf), PDF_PAGES)):
            images.append(pdf[i].render(scale=PDF_SCALE).to_pil())
    else:
        try:
            img = Image.open(io.BytesIO(data))
            img.seek(0)
            images.append(ImageOps.exif_transpose(img))
        except Exception as exc:  # noqa: BLE001 - any unreadable image
            raise AIError("This image could not be opened") from exc
    out = []
    for img in images:
        img = img.convert("RGB")
        img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        out.append(buf.getvalue())
    return out, ""


def read_receipt(name: str, data: bytes, *, user: str, sales: bool = False) -> dict:
    images, text = _pages(name, data)
    prompt = (SALES_PROMPT if sales else RECEIPT_PROMPT) + (f"\n\nThe document (UBL/XML e-invoice):\n{text}" if text else "")
    raw = _json(prompt, feature=FEATURE_RECEIPT, user=user, images=images, max_output_tokens=1500)
    total = _num(raw.get("total"))
    out = {
        "isInvoice": bool(raw.get("isInvoice", True)),
        "supplier": str(raw.get("supplier") or "").strip()[:120],
        "date": _day(raw.get("date")),
        "invoiceNumber": str(raw.get("invoiceNumber") or "").strip()[:60],
        "total": total,
        "vat": _num(raw.get("vat")),
        "currency": str(raw.get("currency") or "EUR").strip().upper()[:3] or "EUR",
        "description": str(raw.get("description") or "").strip()[:120],
        "confidence": raw.get("confidence") if raw.get("confidence") in ("high", "medium", "low") else "low",
    }
    parts = [out["supplier"], f"nr {out['invoiceNumber']}" if out["invoiceNumber"] else "",
             out["date"] or "", out["description"]]
    out["remarks"] = " · ".join(p for p in parts if p)[:250]
    return out


# -- 2. unmatched bank lines ------------------------------------------------------------------
BANK_PROMPT = """You help a small company's director understand bank lines that are not booked yet
(parked on "Rekening onbekend"). For each bank line, suggest what it most likely is:
- "invoice": it pays or is paid by one of the open invoices listed (give its key, e.g. "I3"),
- "account": it belongs on one of the accounts listed (give the account code),
- "unknown": nothing fits well.
Match on amount, counterparty name and references in the description. A payment from or to the
director personally usually goes to the rekening courant account. Only use keys and codes from
the lists. Reply with JSON:
{"suggestions": [{"id": the bank line id, "type": "invoice" | "account" | "unknown",
  "invoice": key or null, "account": code or null,
  "why": one short sentence in English, "confidence": "high" | "medium" | "low"}]}"""


def bank_suggestions(lines: list[dict], invoices: list[dict], accounts: dict[str, str], *, user: str) -> list[dict]:
    lines = lines[:MAX_BANK_LINES]
    if not lines:
        return []
    candidates = [i for i in invoices if i["status"] in ("open", "partial", "overdue", "pending")]
    candidates = candidates[:MAX_CANDIDATE_INVOICES]
    keys = {f"I{n + 1}": inv for n, inv in enumerate(candidates)}
    chart = dict(list(sorted(accounts.items()))[:MAX_ACCOUNTS])
    data = {
        "bankLines": [{"id": line["id"], "date": line["date"], "amount": line["amount"], "counterparty": line["contact"],
                       "description": line["summary"][:300]} for line in lines],
        "openInvoices": [{"key": k, "kind": i["kind"], "date": i["date"], "counterparty": i["contact"],
                          "reference": i["reference"], "description": i["description"][:120], "amount": i["amount"],
                          "open": i["open"], "status": i["status"]} for k, i in keys.items()],
        "accounts": [{"code": c, "name": n} for c, n in chart.items()],
    }
    raw = _json(f"{BANK_PROMPT}\n\nData:\n{json.dumps(data, ensure_ascii=False)}", feature=FEATURE_BANK, user=user,
                max_output_tokens=6000)
    ids = {line["id"] for line in lines}
    out = []
    for s in raw.get("suggestions") or []:
        if not isinstance(s, dict) or s.get("id") not in ids:
            continue
        kind = s.get("type")
        confidence = s.get("confidence") if s.get("confidence") in ("high", "medium", "low") else "low"
        item = {"id": s["id"], "type": "unknown", "why": str(s.get("why") or "")[:300], "confidence": confidence}
        if kind == "invoice" and s.get("invoice") in keys:
            inv = keys[s["invoice"]]
            item.update(type="invoice", invoice={k: inv[k] for k in ("id", "kind", "date", "contact", "reference",
                                                                       "amount", "open", "status")})
        elif kind == "account" and str(s.get("account")) in chart:
            code = str(s["account"])
            item.update(type="account", account={"code": code, "name": chart[code]})
        out.append(item)
    return out


# -- 3. the mail to the accountant -----------------------------------------------------------
LANGUAGES = {"nl": "Dutch (Belgian usage)", "fr": "French", "en": "English"}

MAIL_SYSTEM = """You write a short, friendly e-mail from a small company's director to their accountant.
Use only the points given; do not add facts, amounts or dates. Group related points, keep every
amount, date and invoice reference exactly as given, and ask clearly what the accountant should do.
No subject line. End with a greeting but no name."""


def accountant_mail(points: list[dict], *, company: str, platform: str, language: str, user: str) -> str:
    if not points:
        raise AIError("There is nothing to mail: no checks with points for the accountant")
    language = LANGUAGES.get(language, LANGUAGES["nl"])
    lines = "\n".join(f"- {p['line']}\n" + "\n".join(f"  - {i}" for i in p["items"]) for p in points)
    prompt = (f"Write it in {language}. Company: {company or 'my company'}. Bookkeeping platform: {platform}.\n\n"
              f"Points:\n{lines}")
    return _text([{"role": "system", "content": MAIL_SYSTEM}, {"role": "user", "content": prompt}],
                 feature=FEATURE_MAIL, user=user, max_output_tokens=2500)


# -- 4. questions about the books ------------------------------------------------------------
QUESTION_SYSTEM = """You answer a small company director's questions about their own books.
Use only the figures in the JSON below; they come from the bookkeeping and are correct. Never
invent or estimate a number that is not there, and say so when the data cannot answer the
question. Explain in plain words, briefly (a few sentences or a short list), in the language of
the question. Amounts are in euro; expenses and income are per calendar year; the current year
runs to date. You may compare and add up the given figures. You give no tax or legal advice:
for that, suggest asking the accountant."""


def answer(question: str, history: list[dict], facts: dict, *, user: str) -> str:
    question = question.strip()[:MAX_QUESTION]
    if not question:
        raise AIError("Ask a question first")
    messages = [{"role": "system", "content": f"{QUESTION_SYSTEM}\n\nToday: {date.today().isoformat()}\n"
                                              f"Data:\n{json.dumps(facts, ensure_ascii=False)}"}]
    for turn in history[-MAX_HISTORY:]:
        if turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
            messages.append({"role": turn["role"], "content": turn["content"][:2000]})
    messages.append({"role": "user", "content": question})
    return _text(messages, feature=FEATURE_QUESTION, user=user)


# -- 5. Dutch charts of accounts --------------------------------------------------------------
CHART_PROMPT = """These are accounts from a Dutch (RGS-style) chart of accounts. The app's reports
expect Belgian categories. Give every account exactly one role from this list:
{roles}
Use "balance" for every other balance-sheet account (fixed assets, stock, VAT, loans, equity...).
Reply with JSON: {{"accounts": [{{"code": the account code, "role": one role key}}]}}"""


def map_chart(accounts: dict[str, str], *, user: str) -> dict[str, str]:
    """Proposed role per account code; the user confirms before it is used."""
    roles = "\n".join(f"- {key}: {label}" for key, label in ROLES.items())
    items = sorted(accounts.items())
    out: dict[str, str] = {}
    for start in range(0, len(items), CHART_BATCH):
        batch = items[start:start + CHART_BATCH]
        data = [{"code": c, "name": n} for c, n in batch]
        raw = _json(f"{CHART_PROMPT.format(roles=roles)}\n\nAccounts:\n{json.dumps(data, ensure_ascii=False)}",
                    feature=FEATURE_CHART, user=user, max_output_tokens=8000)
        codes = {c for c, _ in batch}
        for row in raw.get("accounts") or []:
            if isinstance(row, dict) and str(row.get("code")) in codes and row.get("role") in ROLES:
                out[str(row["code"])] = row["role"]
    for code, _ in items:
        out.setdefault(code, "balance")
    return out


# -- 6. possible duplicate invoices ----------------------------------------------------------
DUPLICATE_PROMPT = """A small company's books hold two or more purchase documents from the same
supplier, for the same amount, on the same date. Decide from the documents themselves whether
they are the SAME invoice uploaded twice (same invoice number, same lines; a scan and a PDF of
one invoice count as the same) or DIFFERENT invoices that happen to match (other number, other
period, other goods). The documents follow in order: {labels}.
Reply with JSON: {{"same": true | false | null if you cannot tell,
 "why": one short sentence in English naming what decided it (e.g. the invoice numbers),
 "confidence": "high" | "medium" | "low"}}"""


def compare_duplicates(groups: list[dict], load, *, user: str) -> dict[str, dict]:
    """item key -> {same, why, confidence}. `load(file)` gives a document's {name, data}; the first
    page of each copy is enough to tell them apart."""
    out: dict[str, dict] = {}
    for group in groups[:MAX_DUPLICATE_GROUPS]:
        docs = [d for d in group["docs"] if d.get("file")][:3]
        if len(docs) < 2:
            continue
        images, texts, labels = [], [], []
        for n, doc in enumerate(docs):
            letter = "ABC"[n]
            try:
                found = load(doc["file"])
                pages, text = _pages(found["name"], found["data"])
            except Exception:  # noqa: BLE001 - one unreadable copy: no verdict for this group
                images = []
                break
            if text:
                texts.append(f"Document {letter} (XML e-invoice):\n{text[:XML_CHARS // 3]}")
                labels.append(f"{letter} as text below")
            else:
                images += pages[:1]
                labels.append(f"{letter} as image {len(images)}")
        if len(labels) < 2:
            continue
        prompt = DUPLICATE_PROMPT.format(labels=", ".join(labels)) + ("\n\n" + "\n\n".join(texts) if texts else "")
        raw = _json(prompt, feature=FEATURE_DUPLICATES, user=user, images=images, max_output_tokens=800)
        same = raw.get("same")
        out[group["key"]] = {
            "same": same if isinstance(same, bool) else None,
            "why": str(raw.get("why") or "")[:300],
            "confidence": raw.get("confidence") if raw.get("confidence") in ("high", "medium", "low") else "low",
        }
    return out


# -- 7. cost bookings to ask about ------------------------------------------------------------
REVIEW_PROMPT = """You help the director of a small Belgian or Dutch company look over this year's
cost and asset bookings before talking to their accountant. Each group is one supplier on one
account, with the number of bookings, the total and example descriptions. Flag only the groups
that are worth a question:
- the supplier clearly does not fit the account (e.g. a restaurant on office supplies, fuel on rent),
- it looks private rather than for the company (e.g. toys, groceries, holidays),
- something durable worth more than about 1000 euro booked as a cost, or a small cost as a fixed asset.
Most bookings are fine: flag at most {max} groups, and none when nothing stands out. Do not judge
VAT or tax treatment. Only use group keys and account codes from the lists. Reply with JSON:
{{"flags": [{{"key": the group key, "suggest": a better account code from the list or null,
  "why": one short sentence in English, "confidence": "high" | "medium" | "low"}}]}}"""


def review_bookings(groups: list[dict], accounts: dict[str, str], *, user: str) -> list[dict]:
    """The AI's flags, kept only when they name a real group (and a real account, if any)."""
    if not groups:
        return []
    data = {
        "groups": [{"key": g["key"], "supplier": g["who"], "account": f"{g['code']} {g['name']}".strip(),
                    "bookings": g["count"], "total": g["total"], "examples": g["examples"]} for g in groups],
        "accounts": [{"code": c, "name": n} for c, n in sorted(accounts.items())[:MAX_ACCOUNTS]],
    }
    raw = _json(f"{REVIEW_PROMPT.format(max=MAX_REVIEW_FLAGS)}\n\nData:\n{json.dumps(data, ensure_ascii=False)}",
                feature=FEATURE_REVIEW, user=user, max_output_tokens=4000)
    keys = {g["key"]: g for g in groups}
    out, seen = [], set()
    for f in raw.get("flags") or []:
        if not isinstance(f, dict) or f.get("key") not in keys or f["key"] in seen:
            continue
        seen.add(f["key"])
        suggest = str(f.get("suggest") or "")
        out.append({
            "key": f["key"],
            "suggest": suggest if suggest in accounts and suggest != keys[f["key"]]["code"] else None,
            "why": str(f.get("why") or "").strip()[:300],
            "confidence": f.get("confidence") if f.get("confidence") in ("high", "medium", "low") else "low",
        })
    return out[:MAX_REVIEW_FLAGS]
