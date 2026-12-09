"""The avatars every app offers instead of an uploaded photo (../SPEC.md, Avatars).

A user stores an avatar id (``a01`` … ``a24``); the phone draws it (``lfd_account``'s ``Avatars``).
Who never picked one gets ``fallback_avatar(user id)``, the same FNV-1a hash as the phone's.
"""

from typing import Optional

AVATAR_IDS: tuple[str, ...] = tuple(f"a{i:02d}" for i in range(1, 25))


def is_avatar(value: object) -> bool:
    return isinstance(value, str) and value in AVATAR_IDS


def fallback_avatar(seed: object) -> str:
    """The avatar ``seed`` (the user's id) always gets."""
    value = 0x811C9DC5
    for byte in str(seed).encode("utf-8"):
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return AVATAR_IDS[value % len(AVATAR_IDS)]


def resolve_avatar(stored: Optional[str], seed: object) -> str:
    """``stored`` when it is an avatar id, else the user's fallback: what the API returns."""
    return stored if is_avatar(stored) else fallback_avatar(seed)


def check_avatar(value: str) -> str:
    """For a pydantic validator: ``value`` when it is an avatar id, else ``ValueError``."""
    if not is_avatar(value):
        raise ValueError("Unknown avatar")
    return value
