from datetime import datetime, timezone, timedelta
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
import base64
import jwt

from lfd_premium import StoreConfig
from lfd_premium import apple as service
from lfd_premium.apple import AppStoreVerificationError

CONFIG = StoreConfig(
    product_ids=frozenset({"talivo_premium_monthly", "talivo_premium_yearly"}),
    apple_bundle_id="ai.learnfromdata.talivo",
    apple_shared_secret="secret",
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def test_verify_app_store_subscription_falls_back_to_sandbox(monkeypatch):
    future_ms = int((datetime.now(timezone.utc) + timedelta(days=10)).timestamp() * 1000)

    calls = []

    def _fake_post(url, **_kwargs):  # noqa: ANN001
        calls.append(url)
        if "buy.itunes" in url:
            return _FakeResponse(200, {"status": 21007})
        return _FakeResponse(
            200,
            {
                "status": 0,
                "receipt": {"bundle_id": "ai.learnfromdata.talivo"},
                "latest_receipt_info": [
                    {
                        "product_id": "talivo_premium_monthly",
                        "expires_date_ms": str(future_ms),
                        "original_transaction_id": "orig-tx-1",
                        "is_in_billing_retry_period": "0",
                    }
                ],
            },
        )

    monkeypatch.setattr(service.requests, "post", _fake_post)

    info = service.verify_app_store_subscription(config=CONFIG, 
        purchase_token="receipt-base64",
        expected_product_id="talivo_premium_monthly",
    )

    assert len(calls) == 2
    assert info.status == "active"
    assert info.product_id == "talivo_premium_monthly"
    assert info.original_transaction_id == "orig-tx-1"


def test_verify_app_store_subscription_handles_expired(monkeypatch):
    past_ms = int((datetime.now(timezone.utc) - timedelta(days=1)).timestamp() * 1000)

    def _fake_post(_url, **_kwargs):  # noqa: ANN001
        return _FakeResponse(
            200,
            {
                "status": 0,
                "receipt": {"bundle_id": "ai.learnfromdata.talivo"},
                "latest_receipt_info": [
                    {
                        "product_id": "talivo_premium_monthly",
                        "expires_date_ms": str(past_ms),
                        "original_transaction_id": "orig-tx-exp",
                    }
                ],
            },
        )

    monkeypatch.setattr(service.requests, "post", _fake_post)

    info = service.verify_app_store_subscription(config=CONFIG, purchase_token="receipt-base64")
    assert info.status == "expired"


def _test_root_and_leaf():
    root_key = ec.generate_private_key(ec.SECP256R1())
    root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Test Root")])
    now = datetime.now(timezone.utc)
    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(root_key, hashes.SHA256())
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Test Leaf")])
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(2)
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=30))
        .sign(root_key, hashes.SHA256())
    )
    return root_cert, leaf_key, leaf_cert


def _signed_transaction(leaf_key, leaf_cert, payload: dict) -> str:
    der = leaf_cert.public_bytes(serialization.Encoding.DER)
    x5c = [base64.b64encode(der).decode("ascii")]
    return jwt.encode(payload, leaf_key, algorithm="ES256", headers={"x5c": x5c})


def test_verify_jws_transaction_active(monkeypatch):
    root_cert, leaf_key, leaf_cert = _test_root_and_leaf()
    future_ms = int((datetime.now(timezone.utc) + timedelta(days=10)).timestamp() * 1000)
    token = _signed_transaction(
        leaf_key,
        leaf_cert,
        {
            "bundleId": "ai.learnfromdata.talivo",
            "productId": "talivo_premium_yearly",
            "originalTransactionId": "orig-jws-1",
            "expiresDate": future_ms,
        },
    )
    info = service.verify_jws_transaction(token, config=CONFIG, trusted_root=root_cert)
    assert info.status == "active"
    assert info.product_id == "talivo_premium_yearly"
    assert info.original_transaction_id == "orig-jws-1"


def test_verify_jws_transaction_bundle_mismatch(monkeypatch):
    root_cert, leaf_key, leaf_cert = _test_root_and_leaf()
    future_ms = int((datetime.now(timezone.utc) + timedelta(days=10)).timestamp() * 1000)
    token = _signed_transaction(
        leaf_key,
        leaf_cert,
        {
            "bundleId": "com.other.app",
            "productId": "talivo_premium_monthly",
            "originalTransactionId": "orig-jws-2",
            "expiresDate": future_ms,
        },
    )
    try:
        service.verify_jws_transaction(token, config=CONFIG, trusted_root=root_cert)
        assert False, "expected bundle mismatch"
    except AppStoreVerificationError as error:
        assert "bundle id mismatch" in str(error)


def test_verify_jws_transaction_expired(monkeypatch):
    root_cert, leaf_key, leaf_cert = _test_root_and_leaf()
    past_ms = int((datetime.now(timezone.utc) - timedelta(days=1)).timestamp() * 1000)
    token = _signed_transaction(
        leaf_key,
        leaf_cert,
        {
            "bundleId": "ai.learnfromdata.talivo",
            "productId": "talivo_premium_monthly",
            "originalTransactionId": "orig-jws-exp",
            "expiresDate": past_ms,
        },
    )
    info = service.verify_jws_transaction(token, config=CONFIG, trusted_root=root_cert)
    assert info.status == "expired"


def test_verify_jws_rejects_unknown_product(monkeypatch):
    root_cert, leaf_key, leaf_cert = _test_root_and_leaf()
    future_ms = int((datetime.now(timezone.utc) + timedelta(days=10)).timestamp() * 1000)
    token = _signed_transaction(
        leaf_key,
        leaf_cert,
        {
            "bundleId": "ai.learnfromdata.talivo",
            "productId": "coins_pack",
            "originalTransactionId": "orig-jws-bad",
            "expiresDate": future_ms,
        },
    )
    try:
        service.verify_jws_transaction(token, config=CONFIG, trusted_root=root_cert)
        assert False, "expected unknown product"
    except AppStoreVerificationError as error:
        assert "Unexpected App Store product id" in str(error)


def test_verify_app_store_subscription_routes_jws(monkeypatch):
    root_cert, leaf_key, leaf_cert = _test_root_and_leaf()
    future_ms = int((datetime.now(timezone.utc) + timedelta(days=10)).timestamp() * 1000)
    token = _signed_transaction(
        leaf_key,
        leaf_cert,
        {
            "bundleId": "ai.learnfromdata.talivo",
            "productId": "talivo_premium_monthly",
            "originalTransactionId": "orig-route",
            "expiresDate": future_ms,
        },
    )
    monkeypatch.setattr(service, "_load_apple_root_ca", lambda: root_cert)
    info = service.verify_app_store_subscription(config=CONFIG, purchase_token=token)
    assert info.status == "active"
    assert info.product_id == "talivo_premium_monthly"


def test_choose_receipt_item_prefers_known_yearly():
    items = [
        {"product_id": "something_else", "expires_date_ms": "9"},
        {"product_id": "talivo_premium_yearly", "expires_date_ms": "8"},
        {"product_id": "talivo_premium_monthly", "expires_date_ms": "7"},
    ]
    chosen = service._choose_receipt_item(items, None, CONFIG.product_ids)
    assert chosen["product_id"] == "talivo_premium_yearly"
