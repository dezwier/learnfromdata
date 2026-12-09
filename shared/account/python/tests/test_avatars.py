import pytest

from lfd_account import AVATAR_IDS, check_avatar, fallback_avatar, resolve_avatar


def test_ids():
    assert len(AVATAR_IDS) == 24
    assert AVATAR_IDS[0] == "a01" and AVATAR_IDS[-1] == "a24"


def test_fallback_matches_the_phone():
    # Same values as flutter/test/avatars_test.dart.
    assert fallback_avatar(1) == "a05"
    assert fallback_avatar(42) == "a12"
    assert fallback_avatar("rex") == "a09"


def test_resolve_and_check():
    assert resolve_avatar("a09", 1) == "a09"
    assert resolve_avatar(None, 1) == "a05"
    assert resolve_avatar("https://x/photo.jpg", 1) == "a05"
    assert check_avatar("a24") == "a24"
    with pytest.raises(ValueError):
        check_avatar("a25")
