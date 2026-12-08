"""
Apple App Store server-side subscription verification.

StoreKit 2 sends a JWS signed transaction. Older clients may still send a
verifyReceipt payload. Both paths are accepted.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import jwt
import requests
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from jwt.exceptions import InvalidTokenError

from lfd_premium.config import StoreConfig

_PRODUCTION_VERIFY_RECEIPT_URL = "https://buy.itunes.apple.com/verifyReceipt"
_SANDBOX_VERIFY_RECEIPT_URL = "https://sandbox.itunes.apple.com/verifyReceipt"

_APPLE_ROOT_CA_G3_PATH = Path(__file__).resolve().parent / "certs" / "AppleRootCA-G3.pem"


@dataclass
class AppStoreSubscriptionInfo:
    """Result of successful App Store subscription verification."""

    expires_at_utc: datetime
    status: str  # active | in_grace_period | canceled | expired
    product_id: Optional[str] = None
    original_transaction_id: Optional[str] = None


class AppStoreVerificationError(Exception):
    """Raised when App Store verification fails."""


def _load_apple_root_ca() -> x509.Certificate:
    pem = _APPLE_ROOT_CA_G3_PATH.read_bytes()
    return x509.load_pem_x509_certificate(pem)


def _to_utc_from_millis(raw: str | int | None) -> Optional[datetime]:
    if raw is None:
        return None
    try:
        value = int(raw)
        return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
    except (TypeError, ValueError):
        return None


def _cert_valid_at(cert: x509.Certificate, now: datetime) -> bool:
    try:
        return cert.not_valid_before_utc <= now <= cert.not_valid_after_utc
    except AttributeError:
        nbf = cert.not_valid_before.replace(tzinfo=timezone.utc)
        naf = cert.not_valid_after.replace(tzinfo=timezone.utc)
        return nbf <= now <= naf


def _certs_match(left: x509.Certificate, right: x509.Certificate) -> bool:
    return left.fingerprint(hashes.SHA256()) == right.fingerprint(hashes.SHA256())


def _verify_cert_signature(issuer: x509.Certificate, child: x509.Certificate) -> None:
    public_key = issuer.public_key()
    hash_alg = child.signature_hash_algorithm
    if hash_alg is None:
        raise AppStoreVerificationError("App Store JWS certificate is missing a signature hash.")
    try:
        if isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(child.signature, child.tbs_certificate_bytes, ec.ECDSA(hash_alg))
        elif isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(
                child.signature,
                child.tbs_certificate_bytes,
                padding.PKCS1v15(),
                hash_alg,
            )
        else:
            raise AppStoreVerificationError("Unsupported App Store JWS certificate key type.")
    except InvalidSignature as error:
        raise AppStoreVerificationError("Invalid App Store JWS certificate chain.") from error


def _verify_cert_chain(certs: list[x509.Certificate], trusted_root: x509.Certificate) -> None:
    now = datetime.now(timezone.utc)
    if not certs:
        raise AppStoreVerificationError("App Store JWS is missing an x5c certificate chain.")
    for cert in certs:
        if not _cert_valid_at(cert, now):
            raise AppStoreVerificationError("App Store JWS certificate is expired.")
    if not _cert_valid_at(trusted_root, now):
        raise AppStoreVerificationError("Trusted Apple root certificate is expired.")

    for index in range(len(certs) - 1):
        _verify_cert_signature(certs[index + 1], certs[index])
    if not _certs_match(certs[-1], trusted_root):
        _verify_cert_signature(trusted_root, certs[-1])


def looks_like_jws(token: str) -> bool:
    parts = token.strip().split(".")
    return len(parts) == 3 and all(parts)


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _status_from_jws_payload(payload: dict[str, Any], now_utc: datetime) -> str:
    if payload.get("revocationDate") or payload.get("revocation_date"):
        return "canceled"
    expiry = _to_utc_from_millis(payload.get("expiresDate") or payload.get("expires_date"))
    if not expiry:
        return "expired"
    if expiry <= now_utc:
        return "expired"
    return "active"


def verify_jws_transaction(
    purchase_token: str,
    expected_product_id: Optional[str] = None,
    *,
    config: StoreConfig,
    trusted_root: Optional[x509.Certificate] = None,
) -> AppStoreSubscriptionInfo:
    """Verify a StoreKit 2 signed transaction JWS locally."""
    # expected_product_id is kept for API parity with receipts; any known premium id is valid.
    _ = expected_product_id
    token = purchase_token.strip()
    if not looks_like_jws(token):
        raise AppStoreVerificationError("Purchase token is not a JWS.")

    try:
        header = json.loads(_b64url_decode(token.split(".")[0]))
    except (ValueError, json.JSONDecodeError) as error:
        raise AppStoreVerificationError("App Store JWS header is invalid.") from error

    x5c = header.get("x5c")
    if not isinstance(x5c, list) or not x5c:
        raise AppStoreVerificationError("App Store JWS is missing an x5c certificate chain.")

    try:
        certs = [x509.load_der_x509_certificate(base64.b64decode(item)) for item in x5c]
    except (ValueError, TypeError) as error:
        raise AppStoreVerificationError("App Store JWS certificate chain is invalid.") from error

    root = trusted_root if trusted_root is not None else _load_apple_root_ca()
    _verify_cert_chain(certs, root)

    try:
        payload = jwt.decode(
            token,
            key=certs[0].public_key(),
            algorithms=["ES256"],
            options={"verify_aud": False, "verify_iss": False},
        )
    except InvalidTokenError as error:
        raise AppStoreVerificationError("App Store JWS signature is invalid.") from error
    if not isinstance(payload, dict):
        raise AppStoreVerificationError("App Store JWS payload is invalid.")

    bundle_id = (payload.get("bundleId") or payload.get("bundle_id") or "").strip()
    expected_bundle = (config.apple_bundle_id or "").strip()
    if expected_bundle and bundle_id and bundle_id != expected_bundle:
        raise AppStoreVerificationError(
            f"Receipt bundle id mismatch. Expected {expected_bundle}, got {bundle_id}."
        )

    product_id = (payload.get("productId") or payload.get("product_id") or "").strip()
    if product_id not in config.product_ids:
        raise AppStoreVerificationError(f"Unexpected App Store product id: {product_id or 'missing'}.")

    expires_at_utc = _to_utc_from_millis(payload.get("expiresDate") or payload.get("expires_date"))
    if not expires_at_utc:
        raise AppStoreVerificationError("Could not parse App Store subscription expiry.")

    original_transaction_id = (
        payload.get("originalTransactionId")
        or payload.get("original_transaction_id")
        or payload.get("transactionId")
        or payload.get("transaction_id")
    )
    now_utc = datetime.now(timezone.utc)
    return AppStoreSubscriptionInfo(
        expires_at_utc=expires_at_utc,
        status=_status_from_jws_payload(payload, now_utc),
        product_id=product_id or None,
        original_transaction_id=str(original_transaction_id) if original_transaction_id else None,
    )


def _status_from_receipt_item(item: dict[str, Any], now_utc: datetime) -> str:
    if item.get("cancellation_date_ms"):
        return "canceled"

    expiry = _to_utc_from_millis(item.get("expires_date_ms"))
    if not expiry:
        return "expired"

    if expiry <= now_utc:
        return "expired"

    if str(item.get("is_in_billing_retry_period", "0")) == "1":
        return "in_grace_period"

    return "active"


def _post_verify_receipt(url: str, receipt_data: str, shared_secret: str) -> dict[str, Any]:
    body = {
        "receipt-data": receipt_data,
        "password": shared_secret,
        "exclude-old-transactions": True,
    }
    try:
        response = requests.post(url, json=body, timeout=20)
    except requests.RequestException as e:
        raise AppStoreVerificationError(f"Failed to contact App Store verification service: {e}") from e

    if response.status_code != 200:
        raise AppStoreVerificationError(
            f"App Store verification failed with HTTP {response.status_code}: {response.text[:300]}"
        )
    try:
        return response.json()
    except ValueError as e:
        raise AppStoreVerificationError("App Store verification returned invalid JSON.") from e


def _choose_receipt_item(
    sorted_items: list[dict[str, Any]],
    expected_product_id: Optional[str],
    product_ids: frozenset[str],
) -> dict[str, Any]:
    """The newest item for one of the app's premium products, the one the client named first.
    A receipt without any of them is refused, as the StoreKit 2 path refuses an unknown product."""
    premium = [item for item in sorted_items if (item.get("product_id") or "").strip() in product_ids]
    if not premium:
        raise AppStoreVerificationError("The receipt holds no premium subscription of this app.")
    normalized_expected = (expected_product_id or "").strip()
    for item in premium:
        if (item.get("product_id") or "").strip() == normalized_expected:
            return item
    return premium[0]


def _verify_receipt_subscription(
    purchase_token: str,
    expected_product_id: Optional[str] = None,
    *,
    config: StoreConfig,
) -> AppStoreSubscriptionInfo:
    shared_secret = (config.apple_shared_secret or "").strip()
    if not shared_secret:
        raise AppStoreVerificationError(
            "App Store verification is not configured. Set APPLE_SHARED_SECRET."
        )
    if not purchase_token.strip():
        raise AppStoreVerificationError("Missing App Store purchase token/receipt.")

    data = _post_verify_receipt(_PRODUCTION_VERIFY_RECEIPT_URL, purchase_token, shared_secret)
    status_code = int(data.get("status", -1))
    if status_code == 21007:
        data = _post_verify_receipt(_SANDBOX_VERIFY_RECEIPT_URL, purchase_token, shared_secret)
        status_code = int(data.get("status", -1))

    if status_code != 0:
        raise AppStoreVerificationError(
            f"App Store receipt is invalid (status={status_code})."
        )

    receipt = data.get("receipt") or {}
    if config.apple_bundle_id:
        bundle_id = (receipt.get("bundle_id") or "").strip()
        if bundle_id and bundle_id != config.apple_bundle_id:
            raise AppStoreVerificationError(
                f"Receipt bundle id mismatch. Expected {config.apple_bundle_id}, got {bundle_id}."
            )

    latest = data.get("latest_receipt_info") or []
    if not isinstance(latest, list) or not latest:
        latest = receipt.get("in_app") or []
    if not isinstance(latest, list) or not latest:
        raise AppStoreVerificationError("No subscription transactions found in App Store receipt.")

    def _sort_key(item: dict[str, Any]) -> int:
        try:
            return int(item.get("expires_date_ms") or 0)
        except (TypeError, ValueError):
            return 0

    sorted_items = sorted(latest, key=_sort_key, reverse=True)
    chosen = _choose_receipt_item(sorted_items, expected_product_id, config.product_ids)

    expires_at_utc = _to_utc_from_millis(chosen.get("expires_date_ms"))
    if not expires_at_utc:
        raise AppStoreVerificationError("Could not parse App Store subscription expiry.")

    now_utc = datetime.now(timezone.utc)
    status = _status_from_receipt_item(chosen, now_utc)

    return AppStoreSubscriptionInfo(
        expires_at_utc=expires_at_utc,
        status=status,
        product_id=(chosen.get("product_id") or None),
        original_transaction_id=(chosen.get("original_transaction_id") or chosen.get("transaction_id") or None),
    )


def verify_app_store_subscription(
    purchase_token: str,
    expected_product_id: Optional[str] = None,
    *,
    config: StoreConfig,
) -> AppStoreSubscriptionInfo:
    """
    Verify an App Store subscription (JWS or verifyReceipt) and return normalized info.

    Args:
        purchase_token: StoreKit 2 JWS or base64 receipt data.
        expected_product_id: Optional product id to prefer on receipt payloads.
    """
    if not purchase_token.strip():
        raise AppStoreVerificationError("Missing App Store purchase token/receipt.")
    if looks_like_jws(purchase_token):
        return verify_jws_transaction(purchase_token, expected_product_id, config=config)
    return _verify_receipt_subscription(purchase_token, expected_product_id, config=config)
