"""Minimal Yuki SOAP client.

Yuki exposes SOAP 1.1 web services per region:
  https://api.yukiworks.be/ws/<Service>.asmx  (Belgium)
  https://api.yukiworks.nl/ws/<Service>.asmx  (Netherlands)

Most result payloads are untyped XML (`<s:any/>` in the WSDL), so this client
returns parsed rows as flat dictionaries instead of rigid models.
"""

from __future__ import annotations

import base64
import logging
import threading
from datetime import date, datetime
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import httpx

from .ledger import LedgerError
from .ledger import to_float as _num

log = logging.getLogger(__name__)

NS = "http://www.theyukicompany.com/"
SOAP_NS = "http://schemas.xmlsoap.org/soap/envelope/"


# Operations that change data in Yuki. The client refuses them, except for the
# explicitly allowed ones below (uploading a document to the archive).
WRITE_PREFIXES = ("Upload", "Process", "Set", "Delete", "Update", "Create", "Add")
ALLOWED_WRITES = frozenset({"UploadDocumentWithData"})

PURCHASE_FOLDER = 1
PRIVATE_PAYMENT = 10  # "Privé betaald (onkosten nota)"


class YukiError(LedgerError):
    """Raised when Yuki returns a SOAP fault or an unexpected response."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%dT00:00:00")
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return escape(str(value))


def build_envelope(operation: str, params: dict[str, Any]) -> str:
    body = "".join(
        f"<{name}>{_format_value(value)}</{name}>"
        for name, value in params.items()
        if value is not None
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<soap:Envelope xmlns:soap="{SOAP_NS}">'
        f'<soap:Body><{operation} xmlns="{NS}">{body}</{operation}></soap:Body>'
        "</soap:Envelope>"
    )


def parse_response(operation: str, xml_text: str) -> ET.Element | None:
    """Return the `<OperationResult>` element, raising YukiError on faults."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise YukiError(f"Invalid XML from Yuki: {exc}") from exc
    fault = root.find(f".//{{{SOAP_NS}}}Fault")
    if fault is not None:
        message = fault.findtext("faultstring") or "Unknown SOAP fault"
        raise YukiError(message.strip())
    for el in root.iter():
        if _local(el.tag) == f"{operation}Result":
            return el
    return None


_fields_logged = False


def _log_document_fields(docs: list[dict[str, str]]) -> None:
    """Once per process: the field names Yuki's documents carry (no values), and the values of the
    currency-like ones, to find where an invoice's currency is."""
    global _fields_logged
    if _fields_logged or not docs:
        return
    _fields_logged = True
    names = sorted({k for d in docs for k in d})
    cur = sorted({f"{k}={d[k]}" for d in docs for k in d if "urr" in k.lower() and d[k]})
    log.warning("Yuki document fields: %s; currency-like: %s", ", ".join(names), ", ".join(cur[:20]) or "none")


def _flatten(el: ET.Element, prefix: str = "") -> dict[str, str]:
    row: dict[str, str] = {}
    for key, value in el.attrib.items():
        row[f"{prefix}{_local(key)}"] = value
    for child in el:
        name = f"{prefix}{_local(child.tag)}"
        if len(child) or child.attrib:
            row.update(_flatten(child, f"{name}."))
            text = (child.text or "").strip()
            if text:
                row[name] = text
        else:
            row[name] = (child.text or "").strip()
    return row


def rows_from(result: ET.Element | None) -> list[dict[str, str]]:
    """Turn an XML result into a list of flat rows.

    Descends through single-child wrapper elements (e.g. Result -> Administrations)
    until it reaches a level with repeated children, which become the rows.
    """
    if result is None:
        return []
    node = result
    # Stop at elements carrying attributes: those are rows (e.g. <Administration ID="...">).
    while len(node) == 1 and len(node[0]) and not node[0].attrib:
        node = node[0]
    if len(node) == 0:
        return [_flatten(node)] if node.attrib else []
    tags = {_local(child.tag) for child in node}
    if len(tags) == 1 or all(len(child) or child.attrib for child in node):
        rows = [_flatten(child) for child in node]
    else:
        rows = [_flatten(node)]
    # Empty wrappers such as <OutstandingDebtorItems /> mean "no rows".
    return [row for row in rows if any(row.values())]


class YukiClient:
    def __init__(
        self,
        access_key: str,
        region: str = "be",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        can_write: bool = False,
    ) -> None:
        if not access_key:
            raise ValueError("No Yuki access key")
        if region not in ("be", "nl"):
            raise ValueError("Region must be be or nl")
        self.access_key = access_key
        # Read-only unless the user allowed uploads: then UploadDocumentWithData is allowed too.
        self.can_write = can_write
        self.base_url = f"https://api.yukiworks.{region}/ws"
        self._http = httpx.Client(timeout=timeout, transport=transport)
        self._session_id: str | None = None
        self._lock = threading.Lock()

    # -- transport -------------------------------------------------------
    def _raw_call(self, service: str, operation: str, params: dict[str, Any]) -> ET.Element | None:
        # Uploads carry the whole file, base64-encoded: give them more time (nginx stops waiting at 120 s).
        timeout = httpx.Timeout(110.0) if operation in ALLOWED_WRITES else self._http.timeout
        try:
            response = self._http.post(
                f"{self.base_url}/{service}.asmx",
                content=build_envelope(operation, params).encode("utf-8"),
                headers={
                    "Content-Type": "text/xml; charset=utf-8",
                    "SOAPAction": f'"{NS}{operation}"',
                },
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise YukiError(f"could not reach Yuki ({type(exc).__name__})") from exc
        # SOAP faults arrive as HTTP 500 with a fault body; parse before raising.
        if response.status_code >= 400 and "Fault" not in response.text:
            raise YukiError(f"Yuki HTTP {response.status_code}: {response.text[:300]}")
        return parse_response(operation, response.text)

    def session_id(self, refresh: bool = False) -> str:
        with self._lock:
            if self._session_id is None or refresh:
                result = self._raw_call("Accounting", "Authenticate", {"accessKey": self.access_key})
                sid = (result.text or "").strip() if result is not None else ""
                if not sid:
                    raise YukiError("Authentication failed: empty session ID (check your access key)")
                self._session_id = sid
            return self._session_id

    def call(self, service: str, operation: str, session_param: str = "sessionID", **params: Any) -> ET.Element | None:
        """Call an operation with the session ID, re-authenticating once if it expired."""
        if operation.startswith(WRITE_PREFIXES) and (operation not in ALLOWED_WRITES or not self.can_write):
            raise YukiError(f"{operation} is a write operation that this connection does not allow")
        for attempt in range(2):
            sid = self.session_id(refresh=attempt > 0)
            try:
                return self._raw_call(service, operation, {session_param: sid, **params})
            except YukiError as exc:
                if attempt == 0 and "session" in str(exc).lower():
                    continue
                raise
        raise AssertionError("unreachable")

    # -- domain operations -------------------------------------------
    def administrations(self) -> list[dict[str, str]]:
        return rows_from(self.call("Accounting", "Administrations"))

    def gl_account_scheme(self, admin_id: str) -> list[dict[str, str]]:
        return rows_from(self.call("AccountingInfo", "GetGLAccountScheme", administrationID=admin_id))

    def gl_account_balance(self, admin_id: str, on: date) -> list[dict[str, str]]:
        return rows_from(
            self.call("Accounting", "GLAccountBalance", administrationID=admin_id, transactionDate=on)
        )

    def outstanding(self, admin_id: str, kind: str) -> list[dict[str, str]]:
        operation = {"debtors": "OutstandingDebtorItems", "creditors": "OutstandingCreditorItems"}[kind]
        return rows_from(
            self.call(
                "Accounting",
                operation,
                administrationID=admin_id,
                includeBankTransactions=False,
                sortOrder="DateDesc",
            )
        )

    def documents_in_folder(self, folder: int, start: date, end: date) -> list[dict[str, str]]:
        # Pages can overlap (Yuki's startRecord is not strictly 0-based), so keep each document once.
        docs, seen, first = [], set(), 0
        while True:
            page = rows_from(
                self.call(
                    "Archive",
                    "DocumentsInFolder",
                    folderID=folder,
                    sortOrder="DocumentDateDesc",
                    startDate=start,
                    endDate=end,
                    numberOfRecords=100,
                    startRecord=first,
                )
            )
            new = [d for d in page if not d.get("ID") or d["ID"] not in seen]
            seen.update(d["ID"] for d in new if d.get("ID"))
            docs.extend(new)
            if len(page) < 100 or not new:
                return docs
            first += 100

    def payment_methods(self) -> list[dict[str, str]]:
        return rows_from(self.call("Archive", "PaymentMethods"))

    def vat_returns(self, admin_id: str, year: int) -> list[dict[str, str]]:
        """The VAT returns of a year: period and status (Draft, Closed, ...), without amounts."""
        return rows_from(
            self.call("VAT", "VATReturnList", administrationID=admin_id, year=year, modifiedAfter=datetime(2000, 1, 1))
        )

    def document_data(self, document_id: str) -> bytes:
        """The file of an archive document, as it was uploaded."""
        result = self.call("Archive", "DocumentBinaryData", documentID=document_id)
        text = (result.text or "").strip() if result is not None else ""
        try:
            return base64.b64decode(text, validate=False) if text else b""
        except ValueError as exc:
            raise YukiError("the document's file could not be read") from exc

    def upload_document(
        self,
        admin_id: str,
        file_name: str,
        data: bytes,
        amount: float,
        payment_method: int,
        remarks: str = "",
        folder: int = PURCHASE_FOLDER,
    ) -> str:
        """Upload a document to the Yuki archive (the only write this app does).

        Parameter order follows the WSDL sequence, which the .asmx service expects.
        """
        result = self.call(
            "Archive",
            "UploadDocumentWithData",
            fileName=file_name,
            data=data,
            folder=folder,
            administrationID=admin_id,
            currency="EUR",
            amount=f"{amount:.2f}",
            costCategory="",
            paymentMethod=payment_method,
            project="",
            remarks=remarks,
        )
        return (result.text or "").strip() if result is not None else ""

    def transaction_details(self, admin_id: str, start: date, end: date, code: str = "") -> list[dict[str, str]]:
        """All booking lines in a period (every account when `code` is empty)."""
        return rows_from(
            self.call(
                "AccountingInfo",
                "GetTransactionDetails",
                administrationID=admin_id,
                GLAccountCode=code,
                StartDate=start,
                EndDate=end,
                financialMode=0,
            )
        )


# -- adapter: Yuki -> the neutral shapes of ledger.py ----------------------------
SALES_FOLDER, PURCHASE_FOLDER = 2, 1


def _day(value: str | None) -> str:
    return (value or "")[:10]


class YukiLedger:
    """Yuki behind the neutral interface (see ledger.py)."""

    platform = "yuki"

    def __init__(self, client: YukiClient) -> None:
        self.client = client

    @property
    def can_upload(self) -> bool:
        return self.client.can_write

    def companies(self) -> list[dict]:
        return [
            {"id": r.get("ID", ""), "name": r.get("Name", ""), "start": _day(r.get("StartDate"))}
            for r in self.client.administrations()
        ]

    def account_names(self, company: str) -> dict[str, str]:
        try:
            scheme = self.client.gl_account_scheme(company)
        except YukiError:
            return {}
        return {a["code"]: a.get("descripton") or a.get("descriptionNL") or "" for a in scheme if a.get("code")}

    def balances(self, company: str, on: date) -> list[dict]:
        return [
            {"code": r.get("Code", ""), "name": r.get("Description", ""), "amount": _num(r.get("Amount"))}
            for r in self.client.gl_account_balance(company, on)
        ]

    def lines(self, company: str, start: date, end: date) -> list[dict]:
        return [
            {
                "account": r.get("glAccountCode", ""),
                "date": _day(r.get("transactionDate")),
                "description": r.get("description", ""),
                "amount": _num(r.get("transactionAmount")),
                "contact": r.get("fullName", ""),
                "document": r.get("documentID", ""),
                "entry": None,  # Yuki has no booking id here: lines pair on date and description
            }
            for r in self.client.transaction_details(company, start, end)
        ]

    def documents(self, company: str, kind: str, start: date, end: date) -> list[dict]:
        folder = SALES_FOLDER if kind == "sales" else PURCHASE_FOLDER
        found = self.client.documents_in_folder(folder, start, end)
        _log_document_fields(found)
        return [
            {
                "id": d.get("ID", ""),
                "kind": kind,
                "date": _day(d.get("DocumentDate")),
                "contact": d.get("ContactName", ""),
                "subject": d.get("Subject", ""),
                "reference": d.get("Reference", ""),
                "amount": _num(d.get("Amount")),
                "currency": (d.get("Currency") or d.get("Currency.Code") or "EUR").strip().upper(),
                "file": d.get("ID", ""),  # every archive document has its file
            }
            for d in found
        ]

    def open_items(self, company: str, kind: str) -> list[dict]:
        rows = self.client.outstanding(company, "debtors" if kind == "sales" else "creditors")
        return [
            {
                "document": o.get("DocumentID", ""),
                "due": _day(o.get("DueDate")),
                "open": _num(o.get("OpenAmount")),
                "contact": o.get("Contact", ""),
                "description": o.get("Description", ""),
                "reference": o.get("Reference", ""),
            }
            for o in rows
        ]

    def vat_returns(self, company: str, year: int) -> dict[int, str]:
        """Quarter -> "filed" | "draft", for quarterly returns."""
        out = {}
        for r in self.client.vat_returns(company, year):
            start, end = _day(r.get("startDate")), _day(r.get("endDate"))
            if start[:4] != str(year) or not end or int(end[5:7]) - int(start[5:7]) != 2:
                continue  # monthly returns: no quarter status
            status = (r.get("status") or "").lower()
            out[(int(start[5:7]) - 1) // 3 + 1] = "draft" if status == "draft" else "filed"
        return out

    def document_file(self, company: str, file: str) -> dict:
        data = self.client.document_data(file)
        if not data:
            raise YukiError("this document has no file")
        return {"name": "", "data": data}

    def payment_methods(self) -> list[dict]:
        return [
            {"id": int(r["ID"]), "name": r.get("Description", "")}
            for r in self.client.payment_methods()
            if str(r.get("ID", "")).isdigit()
        ]

    def upload(self, company: str, name: str, data: bytes, amount: float, method: int, remarks: str) -> str:
        return self.client.upload_document(company, name, data, amount, method, remarks)
