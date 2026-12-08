"""The app's own session: a JWT signed with the app's secret, and the FastAPI dependencies
that turn ``Authorization: Bearer <jwt>`` into the signed-in user.

```python
tokens = AppTokens(settings)            # reads secret_key, algorithm, access_token_expire_minutes
auth = UserAuth(tokens, User, get_session)

create_access_token = tokens.create
verify_token = tokens.verify
get_current_user = auth.current_user    # 401 without a valid token
get_current_user_optional = auth.optional_user
get_current_admin_user = auth.admin_user
```
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class AppTokens:
    """Issues and checks the app's JWT (``sub`` is the user id as text).

    ``settings`` needs ``secret_key``, ``algorithm`` and ``access_token_expire_minutes``;
    they are read on every call, so tests may change them.
    """

    def __init__(self, settings: Any, *, log_failures: bool = False) -> None:
        self.settings = settings
        self.log_failures = log_failures

    def create(self, data: dict, expires_delta: Optional[timedelta] = None) -> str:
        import jwt

        claims = dict(data)
        claims["exp"] = datetime.now(timezone.utc) + (
            expires_delta or timedelta(minutes=self.settings.access_token_expire_minutes)
        )
        return jwt.encode(claims, self.settings.secret_key, algorithm=self.settings.algorithm)

    def verify(self, token: str) -> Optional[dict]:
        """The claims, or None when the token is expired, tampered with or not a JWT."""
        import jwt

        try:
            return jwt.decode(token, self.settings.secret_key, algorithms=[self.settings.algorithm])
        except jwt.PyJWTError as error:
            if self.log_failures:
                # Stale or tampered tokens are expected; never log the token itself.
                logger.warning("JWT verification failed: %s: %s", type(error).__name__, error)
            return None

    def user_id(self, token: str) -> Optional[int]:
        """The ``sub`` of a valid token as an int, else None."""
        payload = self.verify(token)
        try:
            return int(payload["sub"]) if payload and payload.get("sub") is not None else None
        except (TypeError, ValueError):
            return None


class UserAuth:
    """``current_user``, ``optional_user`` and ``admin_user`` dependencies for the app's user model.

    The answers are the app's (they are part of its API):

    - ``missing``: status and detail without a token (default 401 "Not authenticated").
    - ``invalid_detail``: a bad or expired token; ``payload_detail``: a token without a usable ``sub``.
    - ``www_authenticate``: 401s carry ``WWW-Authenticate: Bearer``.
    - ``admin_detail``: the 403 of ``admin_user`` (the model's ``is_admin``).
    - ``gateway(request, session)``: a user acting through another credential (the admin
      gateway's key), or None to go on with the token.
    """

    def __init__(
        self,
        tokens: "AppTokens",
        model: type,
        get_session: Callable,
        *,
        missing: tuple[int, str] = (401, "Not authenticated"),
        invalid_detail: str = "Invalid authentication credentials",
        payload_detail: Optional[str] = None,
        not_found_detail: str = "User not found",
        www_authenticate: bool = True,
        admin_detail: str = "Admin only",
        gateway: Optional[Callable[[Any, Any], Any]] = None,
    ) -> None:
        from fastapi import Depends, HTTPException, Request
        from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

        bearer = HTTPBearer(auto_error=False)
        headers = {"WWW-Authenticate": "Bearer"} if www_authenticate else None

        def refuse(detail: str, status_code: int = 401) -> HTTPException:
            return HTTPException(status_code=status_code, detail=detail, headers=headers if status_code == 401 else None)

        async def current_user(
            request: Request,
            credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
            session=Depends(get_session),
        ):
            if gateway is not None:
                user = gateway(request, session)
                if user is not None:
                    return user
            if credentials is None:
                raise refuse(missing[1], missing[0])
            payload = tokens.verify(credentials.credentials)
            if payload is None:
                raise refuse(invalid_detail)
            try:
                user_id = int(payload["sub"])
            except (KeyError, TypeError, ValueError):
                raise refuse(payload_detail or invalid_detail) from None
            user = session.get(model, user_id)
            if user is None:
                raise refuse(not_found_detail)
            return user

        async def optional_user(
            request: Request,
            credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
            session=Depends(get_session),
        ):
            if gateway is not None:
                user = gateway(request, session)
                if user is not None:
                    return user
            if credentials is None:
                return None
            user_id = tokens.user_id(credentials.credentials)
            return session.get(model, user_id) if user_id is not None else None

        async def admin_user(user=Depends(current_user)):
            if not getattr(user, "is_admin", False):
                raise HTTPException(status_code=403, detail=admin_detail)
            return user

        self.current_user = current_user
        self.optional_user = optional_user
        self.admin_user = admin_user
