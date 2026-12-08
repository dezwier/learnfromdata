"""The stores' answers, mocked (no network): StoreKit 2 JWS refusals, verifyReceipt statuses and
failures, and Google Play's subscriptionsv2 states, expiries and errors."""

import base64
import json
from datetime import datetime, timedelta, timezone

import httplib2
import jwt
import pytest
import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from googleapiclient.errors import HttpError
from lfd_premium import StoreConfig, apple, google_play
from lfd_premium import subscriptions as module
from lfd_premium.apple import AppStoreVerificationError
from lfd_premium.google_play import GooglePlayVerificationError

BUNDLE = "ai.learnfromdata.talivo"
CONFIG = StoreConfig(
    product_ids=frozenset({"talivo_premium_monthly", "talivo_premium_yearly"}),
    apple_bundle_id=BUNDLE,
    apple_shared_secret="secret",
    google_play_package_name="ai.learnfromdata.talivo",
    google_play_credentials_json='{"type": "service_account"}',
)


def ms(delta: timedelta) -> int:
    return int((datetime.now(timezone.utc) + delta).timestamp() * 1000)


# --- StoreKit 2 JWS -----------------------------------------------------------------------------


def _cert(name, key, issuer_name, issuer_key, *, ca=False, days_before=1, days_after=30):
    now = datetime.now(timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer_name)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=days_before))
        .not_valid_after(now + timedelta(days=days_after))
    )
    if ca:
        builder = builder.add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
    return builder.sign(issuer_key, hashes.SHA256())


@pytest.fixture(scope="module")
def pki():
    root_key = ec.generate_private_key(ec.SECP256R1())
    root = _cert("Test Root", root_key, "Test Root", root_key, ca=True, days_after=365)
    mid_key = ec.generate_private_key(ec.SECP256R1())
    mid = _cert("Test Intermediate", mid_key, "Test Root", root_key, ca=True, days_after=180)
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = _cert("Test Leaf", leaf_key, "Test Intermediate", mid_key)
    other_key = ec.generate_private_key(ec.SECP256R1())
    other_root = _cert("Other Root", other_key, "Other Root", other_key, ca=True)
    return {"root": root, "mid": mid, "mid_key": mid_key, "leaf": leaf, "leaf_key": leaf_key,
            "other_root": other_root, "other_key": other_key}


def der(cert):
    return base64.b64encode(cert.public_bytes(serialization.Encoding.DER)).decode()


def payload(**overrides):
    body = {
        "bundleId": BUNDLE,
        "productId": "talivo_premium_monthly",
        "originalTransactionId": "orig-1",
        "transactionId": "tx-9",
        "expiresDate": ms(timedelta(days=10)),
    }
    body.update(overrides)
    return {k: v for k, v in body.items() if v is not None}


def jws(pki, body=None, *, chain=None, key=None):
    chain = chain if chain is not None else [pki["leaf"], pki["mid"]]
    return jwt.encode(body if body is not None else payload(), key or pki["leaf_key"], algorithm="ES256",
                      headers={"x5c": [der(c) for c in chain]})


def check(pki, token, **kw):
    return apple.verify_jws_transaction(token, config=kw.pop("config", CONFIG), trusted_root=pki["root"], **kw)


def test_jws_through_an_intermediate_is_active(pki):
    info = check(pki, jws(pki))
    assert (info.status, info.product_id, info.original_transaction_id) == ("active", "talivo_premium_monthly", "orig-1")


def test_jws_chain_ending_in_the_root_itself(pki):
    assert check(pki, jws(pki, chain=[pki["leaf"], pki["mid"], pki["root"]])).status == "active"


def test_jws_from_another_root_is_refused(pki):
    other_leaf_key = ec.generate_private_key(ec.SECP256R1())
    other_leaf = _cert("Fake Leaf", other_leaf_key, "Other Root", pki["other_key"])
    token = jws(pki, chain=[other_leaf], key=other_leaf_key)
    with pytest.raises(AppStoreVerificationError, match="certificate chain"):
        check(pki, token)


def test_self_signed_leaf_is_refused(pki):
    key = ec.generate_private_key(ec.SECP256R1())
    self_signed = _cert("Me", key, "Me", key)
    with pytest.raises(AppStoreVerificationError):
        check(pki, jws(pki, chain=[self_signed], key=key))


def test_chain_with_a_missing_intermediate_is_refused(pki):
    with pytest.raises(AppStoreVerificationError, match="certificate chain"):
        check(pki, jws(pki, chain=[pki["leaf"]]))


def test_jws_signed_by_a_key_other_than_the_leaf_is_refused(pki):
    with pytest.raises(AppStoreVerificationError, match="signature is invalid"):
        check(pki, jws(pki, key=pki["mid_key"]))


def test_tampered_jws_payload_is_refused(pki):
    head, _, sig = jws(pki).split(".")
    forged = base64.urlsafe_b64encode(json.dumps(payload(expiresDate=ms(timedelta(days=3650)))).encode())
    with pytest.raises(AppStoreVerificationError, match="signature is invalid"):
        check(pki, f"{head}.{forged.decode().rstrip('=')}.{sig}")


def test_expired_leaf_certificate_is_refused(pki):
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    old = _cert("Old Leaf", leaf_key, "Test Intermediate", pki["mid_key"], days_before=60, days_after=-1)
    with pytest.raises(AppStoreVerificationError, match="certificate is expired"):
        check(pki, jws(pki, chain=[old, pki["mid"]], key=leaf_key))


def test_hs256_jws_is_refused(pki):
    token = jwt.encode(payload(), "a-shared-secret-long-enough-for-hs256!", algorithm="HS256",
                       headers={"x5c": [der(pki["leaf"]), der(pki["mid"])]})
    with pytest.raises(AppStoreVerificationError, match="signature is invalid"):
        check(pki, token)


@pytest.mark.parametrize("headers", [{}, {"x5c": []}, {"x5c": "abc"}])
def test_jws_without_a_chain_is_refused(pki, headers):
    token = jwt.encode(payload(), pki["leaf_key"], algorithm="ES256", headers=headers)
    with pytest.raises(AppStoreVerificationError, match="x5c"):
        check(pki, token)


def test_jws_with_garbage_certificates_is_refused(pki):
    token = jwt.encode(payload(), pki["leaf_key"], algorithm="ES256", headers={"x5c": ["bm90IGEgY2VydA=="]})
    with pytest.raises(AppStoreVerificationError, match="chain is invalid"):
        check(pki, token)


def test_jws_with_a_garbage_header_is_refused(pki):
    with pytest.raises(AppStoreVerificationError, match="header is invalid"):
        check(pki, "bm90IGpzb24.e30.c2ln")


@pytest.mark.parametrize("token", ["", "abc", "a.b", "a..c", "a.b.c.d"])
def test_not_a_jws(pki, token):
    with pytest.raises(AppStoreVerificationError, match="not a JWS"):
        check(pki, token)


def test_jws_revocation_is_canceled(pki):
    info = check(pki, jws(pki, payload(revocationDate=ms(timedelta(hours=-1)))))
    assert info.status == "canceled"


def test_jws_expiry_just_passed_is_expired(pki):
    assert check(pki, jws(pki, payload(expiresDate=ms(timedelta(seconds=-1))))).status == "expired"


def test_jws_expiry_just_ahead_is_active(pki):
    assert check(pki, jws(pki, payload(expiresDate=ms(timedelta(minutes=1))))).status == "active"


def test_jws_without_expiry_is_refused(pki):
    with pytest.raises(AppStoreVerificationError, match="expiry"):
        check(pki, jws(pki, payload(expiresDate=None)))


@pytest.mark.parametrize("product", [None, "", "coins_pack", "TALIVO_PREMIUM_MONTHLY"])
def test_jws_product_must_be_known(pki, product):
    with pytest.raises(AppStoreVerificationError, match="Unexpected App Store product id"):
        check(pki, jws(pki, payload(productId=product)))


def test_jws_without_original_transaction_falls_back_to_transaction_id(pki):
    info = check(pki, jws(pki, payload(originalTransactionId=None)))
    assert info.original_transaction_id == "tx-9"


def test_jws_bundle_is_not_checked_without_a_configured_bundle(pki):
    config = StoreConfig(product_ids=CONFIG.product_ids)
    assert check(pki, jws(pki, payload(bundleId="com.other")), config=config).status == "active"


def test_jws_routes_through_verify_with_the_original_transaction_id(pki, monkeypatch):
    monkeypatch.setattr(apple, "_load_apple_root_ca", lambda: pki["root"])
    v = module.verify("app_store", jws(pki), None, CONFIG)
    assert v.store_subscription_id == "orig-1" and v.status == "active"


def test_jws_refused_by_the_real_apple_root(pki):
    # Our test chain is not Apple's: with the bundled Apple root it must be refused.
    with pytest.raises(AppStoreVerificationError):
        apple.verify_jws_transaction(jws(pki), config=CONFIG)


# --- verifyReceipt ------------------------------------------------------------------------------


class Response:
    def __init__(self, status_code=200, body=None, text=None):
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else json.dumps(body)

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def item(product="talivo_premium_monthly", expires=timedelta(days=10), **extra):
    return {"product_id": product, "expires_date_ms": str(ms(expires)), "original_transaction_id": "orig-r", **extra}


@pytest.fixture
def apple_says(monkeypatch):
    """`apple_says(response, ...)`: what verifyReceipt answers, in order; returns the URLs called."""
    calls = []

    def setup(*responses):
        queue = list(responses)

        def post(url, json=None, timeout=None):
            calls.append((url, json))
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(apple.requests, "post", post)
        return calls

    return setup


def ok(*items, bundle=BUNDLE, **extra):
    return Response(200, {"status": 0, "receipt": {"bundle_id": bundle}, "latest_receipt_info": list(items), **extra})


def receipt(**kw):
    return apple.verify_app_store_subscription("receipt-base64", kw.pop("product", None), config=kw.pop("config", CONFIG))


def test_receipt_sends_the_secret_and_excludes_old_transactions(apple_says):
    calls = apple_says(ok(item()))
    receipt()
    url, body = calls[0]
    assert url == apple._PRODUCTION_VERIFY_RECEIPT_URL
    assert body == {"receipt-data": "receipt-base64", "password": "secret", "exclude-old-transactions": True}


def test_receipt_billing_retry_is_grace(apple_says):
    apple_says(ok(item(is_in_billing_retry_period="1")))
    assert receipt().status == "in_grace_period"


def test_receipt_billing_retry_after_expiry_is_expired(apple_says):
    apple_says(ok(item(expires=timedelta(seconds=-1), is_in_billing_retry_period="1")))
    assert receipt().status == "expired"


def test_receipt_refund_is_canceled(apple_says):
    apple_says(ok(item(cancellation_date_ms=str(ms(timedelta(hours=-1))))))
    assert receipt().status == "canceled"


def test_receipt_latest_expiry_wins(apple_says):
    apple_says(ok(item(expires=timedelta(days=-20), original_transaction_id="old"),
                  item(expires=timedelta(days=10), original_transaction_id="new")))
    assert receipt().original_transaction_id == "new"


def test_receipt_prefers_the_expected_product(apple_says):
    apple_says(ok(item("talivo_premium_yearly", timedelta(days=300)), item("talivo_premium_monthly", timedelta(days=5))))
    assert receipt(product="talivo_premium_monthly").product_id == "talivo_premium_monthly"


def test_receipt_falls_back_to_in_app(apple_says):
    body = {"status": 0, "receipt": {"bundle_id": BUNDLE, "in_app": [item()]}, "latest_receipt_info": []}
    apple_says(Response(200, body))
    assert receipt().status == "active"


def test_receipt_without_transactions_is_refused(apple_says):
    apple_says(Response(200, {"status": 0, "receipt": {"bundle_id": BUNDLE}}))
    with pytest.raises(AppStoreVerificationError, match="No subscription transactions"):
        receipt()


def test_receipt_bundle_mismatch_is_refused(apple_says):
    apple_says(ok(item(), bundle="com.other.app"))
    with pytest.raises(AppStoreVerificationError, match="bundle id mismatch"):
        receipt()


@pytest.mark.parametrize("status", [21002, 21003, 21004, 21008, -1])
def test_receipt_invalid_status_is_refused(apple_says, status):
    apple_says(Response(200, {"status": status}))
    with pytest.raises(AppStoreVerificationError, match=f"status={status}"):
        receipt()


def test_sandbox_receipt_that_is_invalid_there_too(apple_says):
    calls = apple_says(Response(200, {"status": 21007}), Response(200, {"status": 21003}))
    with pytest.raises(AppStoreVerificationError, match="status=21003"):
        receipt()
    assert [c[0] for c in calls] == [apple._PRODUCTION_VERIFY_RECEIPT_URL, apple._SANDBOX_VERIFY_RECEIPT_URL]


def test_receipt_http_error_is_refused(apple_says):
    apple_says(Response(503, None, text="Service Unavailable"))
    with pytest.raises(AppStoreVerificationError, match="HTTP 503"):
        receipt()


def test_receipt_network_failure_is_refused(apple_says):
    apple_says(requests.ConnectionError("down"))
    with pytest.raises(AppStoreVerificationError, match="Failed to contact"):
        receipt()


def test_receipt_invalid_json_is_refused(apple_says):
    apple_says(Response(200, ValueError("not json"), text="<html>"))
    with pytest.raises(AppStoreVerificationError, match="invalid JSON"):
        receipt()


def test_receipt_without_expiry_is_refused(apple_says):
    apple_says(ok({"product_id": "talivo_premium_monthly", "original_transaction_id": "o"}))
    with pytest.raises(AppStoreVerificationError, match="expiry"):
        receipt()


def test_receipt_without_shared_secret_never_calls_apple(apple_says):
    calls = apple_says()
    config = StoreConfig(product_ids=CONFIG.product_ids, apple_bundle_id=BUNDLE)
    with pytest.raises(AppStoreVerificationError, match="APPLE_SHARED_SECRET"):
        receipt(config=config)
    assert calls == []


@pytest.mark.parametrize("token", ["", "   "])
def test_empty_purchase_token_is_refused(apple_says, token):
    calls = apple_says()
    with pytest.raises(AppStoreVerificationError, match="Missing"):
        apple.verify_app_store_subscription(token, config=CONFIG)
    assert calls == []


def test_receipt_without_a_premium_product_is_refused(apple_says):
    apple_says(ok(item("some_other_subscription", timedelta(days=30))))
    with pytest.raises(AppStoreVerificationError, match="no premium"):
        receipt()


def test_receipt_naming_a_non_premium_product_gets_the_premium_item(apple_says):
    premium_id = sorted(CONFIG.product_ids)[0]
    apple_says(ok(item("some_other_subscription", timedelta(days=60)), item(premium_id, timedelta(days=30))))
    info = apple.verify_app_store_subscription("receipt-data", "some_other_subscription", config=CONFIG)
    assert info.product_id == premium_id


# --- Google Play --------------------------------------------------------------------------------


class _Request:
    def __init__(self, answer):
        self.answer = answer

    def execute(self):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def google_says(monkeypatch):
    """`google_says(answer)`: what subscriptionsv2.get returns (or raises); records the call."""
    import googleapiclient.discovery
    from google.oauth2 import service_account

    seen = {}

    def setup(answer):
        class Service:
            def purchases(self):
                return self

            def subscriptionsv2(self):
                return self

            def get(self, packageName, token):
                seen.update(package=packageName, token=token)
                return _Request(answer)

        def build(name, version, credentials=None, cache_discovery=None):
            seen.update(api=(name, version), credentials=credentials)
            return Service()

        monkeypatch.setattr(googleapiclient.discovery, "build", build)
        monkeypatch.setattr(service_account.Credentials, "from_service_account_info",
                            classmethod(lambda cls, info, scopes=None: ("creds", info, tuple(scopes))))
        return seen

    return setup


def rfc3339(delta):
    return (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def play(state, *expiries, product="talivo_premium_monthly"):
    return {"subscriptionState": state,
            "lineItems": [{"productId": product, "expiryTime": rfc3339(e)} for e in expiries]}


def google(token="pt", config=CONFIG):
    return google_play.verify_google_play_subscription(token, config=config)


def test_play_asks_the_right_package_and_token(google_says):
    seen = google_says(play("SUBSCRIPTION_STATE_ACTIVE", timedelta(days=5)))
    info = google("token-1")
    assert seen["package"] == "ai.learnfromdata.talivo" and seen["token"] == "token-1"
    assert seen["api"] == ("androidpublisher", "v3")
    assert seen["credentials"][2] == (google_play.ANDROIDPUBLISHER_SCOPE,)
    assert info.status == "active" and info.product_id == "talivo_premium_monthly"


@pytest.mark.parametrize(
    "state, status",
    [
        ("SUBSCRIPTION_STATE_ACTIVE", "active"),
        ("SUBSCRIPTION_STATE_IN_GRACE_PERIOD", "in_grace_period"),
        ("SUBSCRIPTION_STATE_ON_HOLD", "canceled"),
        ("SUBSCRIPTION_STATE_PAUSED", "canceled"),  # a paused subscription gives no premium
        ("SUBSCRIPTION_STATE_EXPIRED", "expired"),
        ("SUBSCRIPTION_STATE_PENDING", "expired"),
        ("SUBSCRIPTION_STATE_UNSPECIFIED", "expired"),
        ("", "expired"),
    ],
)
def test_play_states(google_says, state, status):
    google_says(play(state, timedelta(days=5)))
    assert google().status == status


def test_play_canceled_but_not_expired_keeps_premium(google_says):
    # Google's CANCELED: auto-renew off, the paid period still runs until expiryTime.
    google_says(play("SUBSCRIPTION_STATE_CANCELED", timedelta(days=5)))
    info = google()
    assert info.status == "active"
    assert info.expires_at_utc > datetime.now(timezone.utc)


def test_play_latest_line_item_expiry_wins(google_says):
    google_says(play("SUBSCRIPTION_STATE_ACTIVE", timedelta(days=-3), timedelta(days=20), timedelta(days=2)))
    expires = google().expires_at_utc
    assert timedelta(days=19) < expires - datetime.now(timezone.utc) <= timedelta(days=20)
    assert expires.tzinfo is not None


def test_play_expiry_with_offset_is_utc(google_says):
    google_says({"subscriptionState": "SUBSCRIPTION_STATE_ACTIVE",
                 "lineItems": [{"productId": "p", "expiryTime": "2030-01-01T02:00:00+02:00"}]})
    assert google().expires_at_utc == datetime(2030, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("answer", [
    {"subscriptionState": "SUBSCRIPTION_STATE_ACTIVE", "lineItems": []},
    {"subscriptionState": "SUBSCRIPTION_STATE_ACTIVE"},
    {"subscriptionState": "SUBSCRIPTION_STATE_ACTIVE", "lineItems": [{"productId": "p", "expiryTime": "soon"}]},
])
def test_play_without_an_expiry_is_refused(google_says, answer):
    google_says(answer)
    with pytest.raises(GooglePlayVerificationError, match="expiry"):
        google()


def test_play_empty_answer_is_refused(google_says):
    google_says({})
    with pytest.raises(GooglePlayVerificationError, match="Empty response"):
        google()


@pytest.mark.parametrize(
    "status, message",
    [(404, "Invalid or expired purchase token"), (400, "Invalid request"), (500, "Failed to verify"),
     (401, "Failed to verify")],
)
def test_play_http_errors(google_says, status, message):
    google_says(HttpError(httplib2.Response({"status": status}), b'{"error": "x"}'))
    with pytest.raises(GooglePlayVerificationError, match=message):
        google()


def test_play_not_configured():
    no_package = StoreConfig(product_ids=CONFIG.product_ids, google_play_credentials_json="{}")
    with pytest.raises(GooglePlayVerificationError, match="GOOGLE_PLAY_PACKAGE_NAME"):
        google(config=no_package)
    no_creds = StoreConfig(product_ids=CONFIG.product_ids, google_play_package_name="ai.x")
    with pytest.raises(GooglePlayVerificationError, match="not configured"):
        google(config=no_creds)


def test_play_credentials_neither_json_nor_file(tmp_path):
    config = StoreConfig(product_ids=CONFIG.product_ids, google_play_package_name="ai.x",
                         google_play_credentials_json=str(tmp_path / "missing.json"))
    with pytest.raises(GooglePlayVerificationError, match="not valid JSON"):
        google(config=config)


def test_play_broken_credentials_json():
    config = StoreConfig(product_ids=CONFIG.product_ids, google_play_package_name="ai.x",
                         google_play_credentials_json="{broken")
    with pytest.raises(GooglePlayVerificationError, match="Invalid service account JSON"):
        google(config=config)


def test_play_credentials_from_a_file(google_says, tmp_path):
    path = tmp_path / "key.json"
    path.write_text('{"type": "service_account", "project_id": "p"}')
    seen = google_says(play("SUBSCRIPTION_STATE_ACTIVE", timedelta(days=5)))
    config = StoreConfig(product_ids=CONFIG.product_ids, google_play_package_name="ai.x",
                         google_play_credentials_json=str(path))
    google(config=config)
    assert seen["credentials"][1] == {"type": "service_account", "project_id": "p"}


def test_play_through_verify_keeps_the_token_as_id(google_says):
    google_says(play("SUBSCRIPTION_STATE_ACTIVE", timedelta(days=5)))
    v = module.verify("google_play", "pt-1", None, CONFIG)
    assert (v.store_subscription_id, v.product_id, v.status) == ("pt-1", "talivo_premium_monthly", "active")


def test_play_refusal_through_verify(google_says):
    google_says(HttpError(httplib2.Response({"status": 404}), b""))
    with pytest.raises(module.VerificationError, match="refunded or revoked"):
        module.verify("google_play", "pt-1", None, CONFIG)
