"""Firebase Admin is mocked: verify_id_token's refusals and claims, delete_user, firebase_app."""

import firebase_admin
import pytest
from firebase_admin import auth
from lfd_account import (
    Claims,
    FirebaseUnavailable,
    InvalidToken,
    delete_user,
    delete_user_after_rows,
    firebase,
    verify_id_token,
)


@pytest.fixture
def admin(monkeypatch):
    """No real Firebase app; `answer` is what auth.verify_id_token gives or raises."""
    monkeypatch.setattr(firebase, "firebase_app", lambda *a, **k: None)
    state = {"answer": {}, "deleted": []}

    def verify(token):
        answer = state["answer"]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def delete(uid):
        answer = state.get("delete")
        if isinstance(answer, BaseException):
            raise answer
        state["deleted"].append(uid)

    monkeypatch.setattr(auth, "verify_id_token", verify)
    monkeypatch.setattr(auth, "delete_user", delete)
    return state


def test_expired_token_is_refused_with_its_own_message(admin):
    admin["answer"] = auth.ExpiredIdTokenError("expired", None)
    with pytest.raises(InvalidToken, match="expired"):
        verify_id_token("t")


@pytest.mark.parametrize(
    "error",
    [
        auth.InvalidIdTokenError("bad signature"),
        auth.RevokedIdTokenError("revoked"),
        ValueError("malformed"),
    ],
)
def test_other_failures_are_an_invalid_token(admin, error):
    admin["answer"] = error
    with pytest.raises(InvalidToken, match="Invalid Firebase token"):
        verify_id_token("t")


def test_invalid_token_is_a_value_error():
    # Callers that catch ValueError still see refused tokens.
    assert issubclass(InvalidToken, ValueError)


@pytest.mark.parametrize("decoded", [{}, {"uid": ""}, {"uid": None, "email": "a@x.com"}])
def test_token_without_uid_is_refused(admin, decoded):
    admin["answer"] = decoded
    with pytest.raises(InvalidToken, match="no uid"):
        verify_id_token("t")


def test_claims_from_a_decoded_token(admin):
    admin["answer"] = {
        "uid": "u1",
        "email": "  Me@Example.COM ",
        "email_verified": True,
        "name": "Me",
        "picture": "https://p",
        "firebase": {"sign_in_provider": "google.com"},
    }
    assert verify_id_token("t") == Claims(
        uid="u1", email="me@example.com", email_verified=True, name="Me", picture="https://p", provider="google.com"
    )


def test_user_id_is_the_uid_when_uid_is_missing(admin):
    admin["answer"] = {"user_id": "u9"}
    claims = verify_id_token("t")
    assert claims.uid == "u9"
    assert claims.email is None and claims.email_verified is False and claims.provider is None


@pytest.mark.parametrize("email", ["", "   ", None])
def test_blank_email_is_none(admin, email):
    admin["answer"] = {"uid": "u1", "email": email, "email_verified": True}
    assert verify_id_token("t").email is None


def test_email_verified_must_be_truthy(admin):
    admin["answer"] = {"uid": "u1", "email": "a@x.com", "email_verified": 0}
    assert verify_id_token("t").email_verified is False


def test_delete_user_without_uid_does_nothing(admin):
    delete_user(None)
    delete_user("")
    assert admin["deleted"] == []


def test_delete_user_deletes(admin):
    delete_user("u1")
    assert admin["deleted"] == ["u1"]


def test_deleting_an_already_deleted_user_is_fine(admin):
    admin["delete"] = auth.UserNotFoundError("gone")
    delete_user("u1")  # no error: account deletion is repeatable


def test_other_delete_failures_reach_the_caller(admin):
    admin["delete"] = RuntimeError("firebase down")
    with pytest.raises(RuntimeError):
        delete_user("u1")


def test_delete_after_rows_deletes(admin):
    assert delete_user_after_rows("u1") is True
    assert admin["deleted"] == ["u1"]


def test_delete_after_rows_without_uid_is_done(admin):
    assert delete_user_after_rows(None) is True
    assert admin["deleted"] == []


def test_delete_after_rows_logs_a_failure_instead_of_raising(admin, caplog):
    """The rows are already gone, so the request has succeeded; the leftover sign-in is logged."""
    admin["delete"] = RuntimeError("firebase down")
    assert delete_user_after_rows("u1") is False
    assert "u1" in caplog.text


def test_delete_after_rows_logs_firebase_unavailable(monkeypatch, caplog):
    def unavailable(*a, **k):
        raise FirebaseUnavailable("no credentials")

    monkeypatch.setattr(firebase, "firebase_app", unavailable)
    assert delete_user_after_rows("u1") is False
    assert "u1" in caplog.text


@pytest.fixture
def fresh_app(monkeypatch):
    monkeypatch.setattr(firebase, "_app", None)
    monkeypatch.setattr(firebase_admin, "_apps", {})
    monkeypatch.delenv("FIREBASE_SERVICE_ACCOUNT_JSON", raising=False)


def test_firebase_app_init_failure_is_unavailable(fresh_app, monkeypatch):
    def broken(*a, **k):
        raise ValueError("no credentials")

    monkeypatch.setattr(firebase_admin, "initialize_app", broken)
    with pytest.raises(FirebaseUnavailable):
        firebase.firebase_app()
    assert firebase._app is None  # the next call tries again


def test_broken_service_account_json_is_unavailable(fresh_app, monkeypatch):
    monkeypatch.setattr(firebase_admin, "initialize_app", lambda *a, **k: pytest.fail("must not initialise"))
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", "{not json")
    with pytest.raises(FirebaseUnavailable):
        firebase.firebase_app()


def test_firebase_app_is_initialised_once(fresh_app, monkeypatch):
    calls = []
    monkeypatch.setattr(firebase_admin, "initialize_app", lambda *a, **k: calls.append(a) or "app")
    assert firebase.firebase_app() == "app"
    assert firebase.firebase_app() == "app"
    assert calls == [()]  # Application Default Credentials, once


def test_user_exists_is_false_only_for_a_deleted_user(monkeypatch):
    from lfd_account.firebase import user_exists

    monkeypatch.setattr(firebase, "firebase_app", lambda *a, **k: None)

    def get_user(uid):
        if uid == "gone":
            raise auth.UserNotFoundError("no user")
        if uid == "down":
            raise RuntimeError("network")
        return object()

    monkeypatch.setattr(auth, "get_user", get_user)
    assert user_exists("here") is True
    assert user_exists("gone") is False
    # Firebase not answering must never hand an account to someone else.
    assert user_exists("down") is True


def test_another_package_initialising_first_is_not_a_failure(fresh_app, monkeypatch):
    # lfd-app-check can start the default app between our check and our initialize_app
    def lost_the_race(*a, **k):
        firebase_admin._apps["[DEFAULT]"] = "their app"
        raise ValueError("The default Firebase app already exists.")

    monkeypatch.setattr(firebase_admin, "initialize_app", lost_the_race)
    monkeypatch.setattr(firebase_admin, "get_app", lambda *a, **k: firebase_admin._apps["[DEFAULT]"])
    assert firebase.firebase_app() == "their app"
