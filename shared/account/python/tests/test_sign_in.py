from dataclasses import dataclass

import pytest

from lfd_account import Claims, EmailInUse, sign_in


@dataclass
class User:
    email: str | None
    firebase_uid: str | None = None


class Store:
    def __init__(self, *users):
        self.users = list(users)

    def by_uid(self, uid):
        return next((u for u in self.users if u.firebase_uid == uid), None)

    def by_email(self, email):
        return next((u for u in self.users if (u.email or "").lower() == email), None)

    def create(self, claims):
        user = User(email=claims.email, firebase_uid=claims.uid)
        self.users.append(user)
        return user

    def sign_in(self, claims):
        return sign_in(claims, by_uid=self.by_uid, by_email=self.by_email, create=self.create)


def claims(uid, email, verified=True):
    return Claims(uid=uid, email=email, email_verified=verified)


def test_new_uid_creates_a_user():
    store = Store()
    result = store.sign_in(claims("u1", "new@example.com"))
    assert result.created and result.user.firebase_uid == "u1"


def test_known_uid_is_the_same_user():
    me = User("me@example.com", "u1")
    result = Store(me).sign_in(claims("u1", "me@example.com"))
    assert result.user is me and not result.created


def test_pre_firebase_user_is_adopted_on_a_verified_email():
    old = User("Old@Example.com")
    result = Store(old).sign_in(claims("u2", "old@example.com"))
    assert result.user is old and old.firebase_uid == "u2" and not result.created


def test_unverified_email_of_a_pre_firebase_user_is_in_use():
    with pytest.raises(EmailInUse):
        Store(User("old@example.com")).sign_in(claims("u2", "old@example.com", verified=False))


def test_email_of_another_firebase_user_is_in_use():
    with pytest.raises(EmailInUse):
        Store(User("a@example.com", "u1")).sign_in(claims("u2", "a@example.com"))


def test_verified_email_change_is_synced():
    me = User("before@example.com", "u1")
    Store(me).sign_in(claims("u1", "after@example.com"))
    assert me.email == "after@example.com"


def test_unverified_email_change_is_not_synced():
    me = User("keep@example.com", "u1")
    Store(me).sign_in(claims("u1", "other@example.com", verified=False))
    assert me.email == "keep@example.com"


def test_email_taken_by_someone_else_is_not_synced():
    me, other = User("me@example.com", "u1"), User("taken@example.com", "u2")
    Store(me, other).sign_in(claims("u1", "taken@example.com"))
    assert me.email == "me@example.com"


def test_no_email_creates_a_user():
    result = Store().sign_in(claims("u3", None, verified=False))
    assert result.created
