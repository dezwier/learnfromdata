"""Minimal Yuki SOAP client.

Yuki exposes SOAP 1.1 web services per region:
  https://api.yukiworks.be/ws/<Service>.asmx  (Belgium)
  https://api.yukiworks.nl/ws/<Service>.asmx  (Netherlands)

Most result payloads are untyped XML (`<s:any/>` in the WSDL), so this client
returns parsed rows as flat dictionaries instead of rigid models.
"""

from __future__ import annotations

import base64
import threading
from datetime import date, datetime
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import httpx

NS = "http://www.theyukicompany.com/"
SOAP_NS = "http://schemas.xmlsoap.org/soap/envelope/"


# Operations that change data in Yuki. The client refuses them, except for the
# explicitly allowed ones below (uploading a document to the archive).
WRITE_PREFIXES = ("Upload", "Process", "Set", "Delete", "Update", "Create", "Add")
ALLOWED_WRITES = frozenset({"UploadDocumentWithData"})

PURCHASE_FOLDER = 1
PRIVATE_PAYMENT = 10  # "Privé betaald (onkosten nota)"


class YukiError(RuntimeError):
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


def to_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value.replace(",", "."))
    except ValueError:
        return None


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

    def gl_account_transactions(self, admin_id: str, code: str, start: date, end: date) -> list[dict[str, str]]:
        return rows_from(
            self.call(
                "Accounting",
                "GLAccountTransactions",
                administrationID=admin_id,
                GLAccountCode=code,
                StartDate=start,
                EndDate=end,
            )
        )

    def net_revenue(self, admin_id: str, start: date, end: date) -> float | None:
        result = self.call("Accounting", "NetRevenue", administrationID=admin_id, StartDate=start, EndDate=end)
        return to_float(result.text if result is not None else None)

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

    def documents(self, start: date, end: date, limit: int = 50) -> list[dict[str, str]]:
        return rows_from(
            self.call(
                "Archive",
                "Documents",
                sortOrder="CreatedDesc",
                startDate=start,
                endDate=end,
                numberOfRecords=limit,
                startRecord=0,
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
