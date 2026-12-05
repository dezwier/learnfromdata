"""Firebase Cloud Messaging. No Firebase configured means nothing is sent.

Both functions return the tokens FCM no longer knows, so the caller can delete them.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _messaging():
    """firebase_admin.messaging with the app's Firebase Admin app, or None."""
    from lfd_account import FirebaseUnavailable, firebase_app

    try:
        firebase_app()
    except FirebaseUnavailable as exc:
        logger.debug("Firebase Admin not available for push: %s", exc)
        return None
    from firebase_admin import messaging

    return messaging


def _is_gone(exc: Exception, messaging) -> bool:
    if isinstance(exc, messaging.UnregisteredError):
        return True
    text = str(exc).lower()
    return "not found" in text or "unregistered" in text


def _send_each(tokens: list[str], build, label: str, messaging=None) -> list[str]:
    messaging = messaging or _messaging()
    if messaging is None or not tokens:
        return []
    gone: list[str] = []
    for token in tokens:
        try:
            message_id = messaging.send(build(messaging, token))
            logger.info("FCM %s ok token=%s... id=%s", label, token[:20], message_id)
        except Exception as exc:  # one bad token must not stop the others
            logger.warning("FCM %s failed token=%s...: %s", label, token[:20], exc)
            if _is_gone(exc, messaging):
                gone.append(token)
    return gone


def send(
    tokens: list[str],
    title: str,
    body: str,
    data: dict | None = None,
    badge: int | None = None,
    *,
    messaging=None,
) -> list[str]:
    """A visible notification to every token. Data values become strings (FCM requires it).

    `badge` sets the app icon count on iOS and the notification count on Android.
    """
    payload = {str(k): str(v) for k, v in (data or {}).items()}

    def build(m, token):
        apns = android = None
        if badge is not None:
            apns = m.APNSConfig(payload=m.APNSPayload(aps=m.Aps(badge=badge, sound="default")))
            android = m.AndroidConfig(notification=m.AndroidNotification(notification_count=badge))
        return m.Message(
            notification=m.Notification(title=title, body=body),
            data=payload,
            token=token,
            apns=apns,
            android=android,
        )

    return _send_each(tokens, build, f"send type={payload.get('type')}", messaging)


def send_badge(tokens: list[str], badge: int, *, messaging=None) -> list[str]:
    """Silently set the app icon badge (after the user read notifications in the app)."""
    data = {"type": "badge_sync", "badge": str(badge)}

    def build(m, token):
        return m.Message(
            data=data,
            token=token,
            apns=m.APNSConfig(
                headers={"apns-priority": "5"},
                payload=m.APNSPayload(aps=m.Aps(badge=badge, content_available=True)),
            ),
            android=m.AndroidConfig(priority="normal", data=data),
        )

    return _send_each(tokens, build, "badge", messaging)
