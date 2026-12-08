"""
Google Play server-side subscription verification.

Uses the Google Play Android Developer API (purchases.subscriptionsv2.get) with a
service account to verify purchase tokens and obtain real subscription state and expiry.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from lfd_premium.config import StoreConfig

logger = logging.getLogger(__name__)

# Scope required for Android Publisher API subscription read
ANDROIDPUBLISHER_SCOPE = "https://www.googleapis.com/auth/androidpublisher"

# Map Google subscriptionState to our subscription status
# We treat ACTIVE and PAUSED as active (user keeps access until expiry); IN_GRACE_PERIOD as in_grace_period.
# CANCELED is Google's "auto-renew turned off": the period already paid for still runs, so it is active
# too, and premium ends with expiryTime like any other (a refund or revocation comes as EXPIRED).
_SUBSCRIPTION_STATE_MAP = {
    "SUBSCRIPTION_STATE_ACTIVE": "active",
    "SUBSCRIPTION_STATE_PAUSED": "active",  # paused subscription still has access until expiry
    "SUBSCRIPTION_STATE_IN_GRACE_PERIOD": "in_grace_period",
    "SUBSCRIPTION_STATE_CANCELED": "active",  # renewal off; access until expiryTime
    "SUBSCRIPTION_STATE_EXPIRED": "expired",
    "SUBSCRIPTION_STATE_ON_HOLD": "canceled",  # payment issue; treat as no access
}


@dataclass
class GooglePlaySubscriptionInfo:
    """Result of successful Google Play subscription verification."""

    expires_at_utc: datetime
    status: str  # active | in_grace_period | canceled | expired
    product_id: Optional[str] = None  # from lineItems if needed


class GooglePlayVerificationError(Exception):
    """Raised when verification fails (invalid token, API error, or not configured)."""


def _get_credentials_json(config: StoreConfig) -> str:
    """The service account JSON from the config (the JSON itself or a file path)."""
    raw = (config.google_play_credentials_json or "").strip()
    if not raw:
        raise GooglePlayVerificationError(
            "Google Play subscription verification is not configured. "
            "Set GOOGLE_PLAY_CREDENTIALS_JSON (service account JSON string or path to JSON file) "
            "and GOOGLE_PLAY_PACKAGE_NAME."
        )
    # If it looks like JSON object, use as-is
    if raw.startswith("{"):
        return raw
    # Otherwise treat as file path
    path = Path(raw)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    raise GooglePlayVerificationError(
        "GOOGLE_PLAY_CREDENTIALS_JSON is not valid JSON and not an existing file path."
    )


def _parse_expiry(expiry_str: Optional[str]) -> Optional[datetime]:
    """Parse RFC 3339 expiry string to UTC datetime."""
    if not expiry_str:
        return None
    try:
        # Python 3.11+ fromisoformat handles Z; for older Python we replace Z with +00:00
        s = expiry_str.replace("Z", "+00:00")
        if s.endswith("+00:00") or s.endswith("Z"):
            dt = datetime.fromisoformat(s)
        else:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def verify_google_play_subscription(
    purchase_token: str,
    package_name: Optional[str] = None,
    *,
    config: StoreConfig,
) -> GooglePlaySubscriptionInfo:
    """
    Verify a Google Play subscription token with the Play Developer API and return
    real expiry and status.

    Args:
        purchase_token: The purchase token from the client (Play Billing).
        package_name: Android app package name. Defaults to config.google_play_package_name.

    Returns:
        GooglePlaySubscriptionInfo with expires_at_utc, status, and optional product_id.

    Raises:
        GooglePlayVerificationError: If not configured, token is invalid, or API call fails.
    """
    pkg = (package_name or config.google_play_package_name or "").strip()
    if not pkg:
        raise GooglePlayVerificationError(
            "Google Play package name is not set. Set GOOGLE_PLAY_PACKAGE_NAME."
        )

    credentials_json = _get_credentials_json(config)
    try:
        creds_dict = json.loads(credentials_json)
    except json.JSONDecodeError as e:
        raise GooglePlayVerificationError(f"Invalid service account JSON: {e}") from e

    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    credentials = service_account.Credentials.from_service_account_info(
        creds_dict,
        scopes=[ANDROIDPUBLISHER_SCOPE],
    )
    service = build("androidpublisher", "v3", credentials=credentials, cache_discovery=False)

    try:
        # googleapiclient.discovery.build returns a Resource with dynamic .purchases() etc.
        result = (
            service.purchases()  # pylint: disable=no-member
            .subscriptionsv2()
            .get(packageName=pkg, token=purchase_token)
            .execute()
        )
    except HttpError as e:
        status = getattr(e, "resp", None)
        status_code = getattr(status, "status", None) if status else None
        reason = (e.content or "").decode("utf-8", errors="replace") if getattr(e, "content", None) else str(e)
        if status_code == 404:
            raise GooglePlayVerificationError(
                "Invalid or expired purchase token. The subscription may have been refunded or revoked."
            ) from e
        if status_code == 400:
            raise GooglePlayVerificationError(
                f"Invalid request to Google Play API: {reason}"
            ) from e
        logger.exception("Google Play API error verifying subscription")
        raise GooglePlayVerificationError(
            f"Failed to verify subscription with Google Play: {reason}"
        ) from e

    if not result:
        raise GooglePlayVerificationError("Empty response from Google Play API.")

    subscription_state = (result.get("subscriptionState") or "").strip()
    status = _SUBSCRIPTION_STATE_MAP.get(
        subscription_state,
        "expired" if subscription_state else "expired",
    )

    # Expiry: take the latest expiry from lineItems (RFC 3339 expiryTime)
    line_items = result.get("lineItems") or []
    latest_expiry: Optional[datetime] = None
    product_id: Optional[str] = None
    for item in line_items:
        expiry_str = item.get("expiryTime")
        if expiry_str:
            dt = _parse_expiry(expiry_str)
            if dt and (latest_expiry is None or dt > latest_expiry):
                latest_expiry = dt
        if not product_id and item.get("productId"):
            product_id = item.get("productId")

    if latest_expiry is None:
        # No expiry in response (e.g. some test or legacy); treat as invalid for server-side truth
        raise GooglePlayVerificationError(
            "Google Play API did not return a subscription expiry. Cannot register subscription."
        )

    return GooglePlaySubscriptionInfo(
        expires_at_utc=latest_expiry,
        status=status,
        product_id=product_id,
    )
