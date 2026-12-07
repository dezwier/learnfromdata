"""Serve an app's media from its store (needs the ``fastapi`` extra)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse, Response

from .store import Cache, MediaStore, content_type_for


def serve(
    store: MediaStore,
    key: str,
    *,
    private: bool = False,
    cache: Optional[str] = None,
    media_type: Optional[str] = None,
    redirect: bool = True,
) -> Optional[Response]:
    """The response for one stored file, or None when the store does not have it.

    - Public (``private=False``): a redirect to the bucket's public origin when it has one
      (the CDN serves the bytes, no Railway egress), else the bytes.
    - Private: a redirect to a one-hour signed link, else the bytes. Check access first.

    ``cache`` is a :class:`Cache` policy (default ``Cache.PERMANENT``, or ``Cache.PRIVATE``
    for private files). ``redirect=False`` always serves the bytes, e.g. while a migration
    may not have copied the key to the bucket yet.
    """
    cache = cache or (Cache.PRIVATE if private else Cache.PERMANENT)
    if redirect:
        url = store.signed_url(key) if private else store.url(key)
        if url:
            # A permanent redirect only where the target never changes.
            status = 301 if cache == Cache.PERMANENT else 302
            return RedirectResponse(url, status_code=status,
                                    headers={} if private else {"Cache-Control": cache})
    data = store.get(key)
    if data is None:
        return None
    return Response(data, media_type=media_type or content_type_for(key), headers={"Cache-Control": cache})


def media_router(store: MediaStore, path: str, key_prefix: str = "", *, cache: str = Cache.PERMANENT) -> APIRouter:
    """``GET {path}/{name}`` for the public object ``{key_prefix}{name}`` (see :func:`serve`).

    Keeps URLs already stored in the database working after a move to R2.
    """
    router = APIRouter()
    path = "/" + path.strip("/")

    @router.get(path + "/{name:path}", include_in_schema=False)
    def media(name: str):
        try:
            key = MediaStore.clean_key(key_prefix + name)
        except ValueError:
            raise HTTPException(status_code=404)
        response = serve(store, key, cache=cache)
        if response is None:
            raise HTTPException(status_code=404)
        return response

    return router
