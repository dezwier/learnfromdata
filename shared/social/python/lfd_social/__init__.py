"""Friends and social: friend requests, friends and blocks between users. See ../SPEC.md."""

from lfd_social.relationships import (
    BLOCKED,
    FRIEND,
    NONE,
    PENDING,
    REQUEST_ACCEPTED,
    REQUEST_RECEIVED,
    SELF,
    Relationships,
    SocialError,
    State,
)

__all__ = [
    "BLOCKED",
    "FRIEND",
    "NONE",
    "PENDING",
    "REQUEST_ACCEPTED",
    "REQUEST_RECEIVED",
    "SELF",
    "Relationships",
    "SocialError",
    "State",
]
