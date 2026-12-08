"""The account and profile routes of SPEC.md#backend that every app answers the same way.

- ``account_router``: ``DELETE /account/data`` and ``DELETE /account`` (204); the app says what deleting means.
- ``username_router``: ``GET /auth/check-username`` for the Profile tab; ``unique_username`` for a new user.
- ``profile_jpeg``: an uploaded profile photo as a JPEG of the app's size.
"""
from typing import Any, Callable, Optional


def account_router(
    *,
    current_user: Callable,
    get_session: Callable,
    delete_data: Callable[[Any, Any], None],
    delete_account: Callable[[Any, Any], None],
    prefix: str = "/account",
    data_description: Optional[str] = "Delete everything the user made in the app; keep the account and sign-in.",
    account_description: Optional[str] = "Delete the account, its data and the Firebase user.",
):
    """FastAPI router: ``DELETE {prefix}/data`` and ``DELETE {prefix}``, both 204.

    ``delete_data(session, user)`` deletes what the user made and keeps the account;
    ``delete_account(session, user)`` commits the rows, deletes the files, then the Firebase user (``delete_user_after_rows``).
    The descriptions are the routes' text in the app's OpenAPI.
    """
    from fastapi import APIRouter, Depends, status

    router = APIRouter(prefix=prefix, tags=["account"])
    delete_user_data, delete_user_account = delete_data, delete_account

    async def delete_data(user=Depends(current_user), session=Depends(get_session)):  # noqa: F811
        delete_user_data(session, user)
        return None

    async def delete_account(user=Depends(current_user), session=Depends(get_session)):  # noqa: F811
        delete_user_account(session, user)
        return None

    router.add_api_route(
        "/data", delete_data, methods=["DELETE"], status_code=status.HTTP_204_NO_CONTENT, description=data_description
    )
    router.add_api_route(
        "", delete_account, methods=["DELETE"], status_code=status.HTTP_204_NO_CONTENT, description=account_description
    )
    return router


def username_taken(session, model: type, username: str, *, attr: str = "username") -> bool:
    """Whether another row of ``model`` has this username (exact match)."""
    from sqlalchemy import select

    column = getattr(model, attr)
    return session.execute(select(model).where(column == username)).scalars().first() is not None


def unique_username(session, model: type, email: Optional[str], *, numbered: Optional[int] = None) -> str:
    """A free username for a new user: the email's name (dots as ``_``, 30 characters, else ``user``),
    then ``name1``, ``name2``…; after ``numbered`` tries, ``name_<8 hex>``."""
    import uuid

    base = ((email or "").split("@")[0].replace(".", "_")[:30]) or "user"
    username, n = base, 0
    while username_taken(session, model, username):
        n += 1
        username = f"{base}{n}" if numbered is None or n < numbered else f"{base}_{uuid.uuid4().hex[:8]}"
    return username


def username_router(
    *,
    model: type,
    current_user: Callable,
    get_session: Callable,
    response_model: Any = None,
    max_length: int = 50,
    prefix: str = "/auth",
    description: Optional[str] = None,
    query_description: Optional[str] = None,
):
    """``GET {prefix}/check-username?username=`` -> ``{"available": bool}``; the user's own name is available.

    ``description`` and ``query_description`` are the route's and the parameter's text in the app's OpenAPI.
    """
    from fastapi import APIRouter, Depends, Query

    router = APIRouter(prefix=prefix, tags=["auth"])

    async def check_username(
        username: str = Query(..., min_length=3, max_length=max_length, description=query_description),
        user=Depends(current_user),
        session=Depends(get_session),
    ):
        if username == user.username:
            return {"available": True}
        return {"available": not username_taken(session, model, username)}

    router.add_api_route(
        "/check-username", check_username, methods=["GET"], response_model=response_model, description=description
    )
    return router


def profile_jpeg(
    content: bytes,
    *,
    square: Optional[int] = None,
    max_edge: Optional[int] = None,
    quality: int = 85,
    exif_transpose: bool = False,
) -> bytes:
    """An uploaded photo as RGB JPEG bytes: center-cropped to ``square`` pixels, or shrunk to fit
    ``max_edge``. Raises ``ValueError("Invalid image file: …")`` when it is not an image. Needs Pillow."""
    import io

    from PIL import Image, ImageOps

    try:
        image = Image.open(io.BytesIO(content))
        image.load()
        if exif_transpose:
            image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"Invalid image file: {error}") from error
    if square:
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((square, square), Image.Resampling.LANCZOS)
    elif max_edge:
        image.thumbnail((max_edge, max_edge))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality)
    return output.getvalue()
