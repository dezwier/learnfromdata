from datetime import date

import httpx
import pytest
from app.yuki import YukiClient, YukiError, build_envelope, parse_response, rows_from

SOAP = '<?xml version="1.0"?><soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"><soap:Body>{}</soap:Body></soap:Envelope>'


def ok(op: str, inner: str) -> str:
    return SOAP.format(f'<{op}Response xmlns="http://www.theyukicompany.com/"><{op}Result>{inner}</{op}Result></{op}Response>')


def fault(msg: str) -> str:
    return SOAP.format(f"<soap:Fault><faultcode>soap:Server</faultcode><faultstring>{msg}</faultstring></soap:Fault>")


def test_envelope_escapes_and_formats():
    xml = build_envelope("Op", {"a": "x<y", "d": date(2026, 1, 2), "b": True, "skip": None, "bin": b"hi"})
    assert "<a>x&lt;y</a>" in xml
    assert "<d>2026-01-02T00:00:00</d>" in xml
    assert "<b>true</b>" in xml
    assert "<bin>aGk=</bin>" in xml
    assert "skip" not in xml


def test_fault_raises():
    with pytest.raises(YukiError, match="bad key"):
        parse_response("Authenticate", fault("bad key"))


def test_rows_from_repeated_children_with_attributes():
    result = parse_response(
        "Administrations",
        ok("Administrations", '<Administrations><Administration ID="a1"><Name>One</Name></Administration>'
           '<Administration ID="a2"><Name>Two</Name></Administration></Administrations>'),
    )
    assert rows_from(result) == [{"ID": "a1", "Name": "One"}, {"ID": "a2", "Name": "Two"}]


def test_rows_from_single_row_keeps_attributes():
    result = parse_response(
        "Administrations",
        ok("Administrations", '<Administrations><Administration ID="a1"><Name>One</Name></Administration></Administrations>'),
    )
    assert rows_from(result) == [{"ID": "a1", "Name": "One"}]


def test_rows_from_nested_fields_are_flattened():
    result = parse_response(
        "X", ok("X", "<Items><Item><Contact><Name>Acme</Name></Contact><Amount>1.5</Amount></Item>"
                     "<Item><Contact><Name>Foo</Name></Contact><Amount>-2</Amount></Item></Items>"),
    )
    assert rows_from(result)[0] == {"Contact.Name": "Acme", "Amount": "1.5"}


def make_client(responses: list[str], seen: list[httpx.Request], can_write: bool = True) -> YukiClient:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = queue.pop(0)
        return httpx.Response(500 if "Fault" in body else 200, text=body)

    return YukiClient("key", region="be", transport=httpx.MockTransport(handler), can_write=can_write)


def test_reauthenticates_on_expired_session():
    seen: list[httpx.Request] = []
    yc = make_client(
        [
            ok("Authenticate", "s1"),
            fault("SessionID is invalid"),
            ok("Authenticate", "s2"),
            ok("Administrations", "<Administrations><Administration ID=\"a1\"><Name>Acme</Name></Administration></Administrations>"),
        ],
        seen,
    )
    assert yc.administrations()[0]["Name"] == "Acme"
    assert seen[0].url == "https://api.yukiworks.be/ws/Accounting.asmx"
    assert seen[1].headers["SOAPAction"] == '"http://www.theyukicompany.com/Administrations"'
    assert b"<sessionID>s2</sessionID>" in seen[3].content


def test_write_operations_are_refused():
    seen: list[httpx.Request] = []
    yc = make_client([], seen)
    with pytest.raises(YukiError, match="does not allow"):
        yc.call("Archive", "UploadDocument", fileName="x")
    with pytest.raises(YukiError, match="does not allow"):
        yc.call("Accounting", "ProcessJournal", xmlDoc="x")
    assert seen == []


def test_upload_document_sends_fields_in_wsdl_order():
    seen: list[httpx.Request] = []
    yc = make_client([ok("Authenticate", "s1"), ok("UploadDocumentWithData", "doc-1")], seen)
    assert yc.upload_document("adm", "bon.pdf", b"%PDF", 88.0, 10, "privé betaald") == "doc-1"
    body = seen[1].content.decode()
    assert seen[1].headers["SOAPAction"] == '"http://www.theyukicompany.com/UploadDocumentWithData"'
    assert str(seen[1].url).endswith("/Archive.asmx")
    order = ["sessionID", "fileName", "data", "folder", "administrationID", "currency",
             "amount", "costCategory", "paymentMethod", "project", "remarks"]
    positions = [body.index(f"<{tag}>") for tag in order]
    assert positions == sorted(positions)
    assert "<data>JVBERg==</data>" in body and "<amount>88.00</amount>" in body
    assert "<paymentMethod>10</paymentMethod>" in body and "<folder>1</folder>" in body


def test_rows_from_empty_wrapper_is_no_rows():
    result = parse_response("OutstandingDebtorItems", ok("OutstandingDebtorItems", "<OutstandingDebtorItems />"))
    assert rows_from(result) == []


def test_network_error_becomes_yuki_error():
    import httpx
    import pytest
    from app.yuki import YukiClient, YukiError

    def fail(request):
        raise httpx.ReadTimeout("slow", request=request)

    yc = YukiClient("key", transport=httpx.MockTransport(fail))
    with pytest.raises(YukiError, match="could not reach Yuki"):
        yc.administrations()


def test_a_sales_invoice_goes_to_the_sales_folder_without_a_payment_method():
    from app.yuki import YukiLedger

    seen = []
    yc = make_client([ok("Authenticate", "s1"), ok("UploadDocumentWithData", "doc-2")], seen)
    assert YukiLedger(yc).upload("adm", "factuur.pdf", b"%PDF", 1210.0, 10, "", kind="sales") == "doc-2"
    body = seen[1].content.decode()
    assert "<folder>2</folder>" in body and "<paymentMethod>0</paymentMethod>" in body


def test_read_only_client_refuses_upload():
    import pytest
    from app.yuki import YukiError

    seen: list[httpx.Request] = []
    yc = make_client([], seen, can_write=False)
    with pytest.raises(YukiError, match="does not allow"):
        yc.upload_document("adm", "bon.pdf", b"%PDF", 88.0, 10)
    assert seen == []


def test_document_data_decodes_the_file():
    seen: list[httpx.Request] = []
    yc = make_client([ok("Authenticate", "s1"), ok("DocumentBinaryData", "JVBERg==")], seen, can_write=False)
    assert yc.document_data("doc-1") == b"%PDF"
    assert str(seen[1].url).endswith("/Archive.asmx")
    assert b"<documentID>doc-1</documentID>" in seen[1].content
