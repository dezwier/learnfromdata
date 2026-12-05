"""Serve an app's media URLs from its store (needs the ``fastapi`` extra)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse, Response

from .store import CACHE_CONTROL, MediaStore, content_type_for


def media_router(store: MediaStore, path: str, key_prefix: str = "") -> APIRouter:
    """``GET {path}/{name}`` for the object ``{key_prefix}{name}``.

    With a public origin the response is a permanent redirect there (the CDN
    serves the bytes, no Railway egress); without one the store's bytes. Keeps
    URLs already stored in the database working after a move to R2.
    """
    router = APIRouter()
    path = "/" + path.strip("/")

    @router.get(path + "/{name:path}", include_in_schema=False)
    def media(name: str):
        try:
            key = MediaStore.clean_key(key_prefix + name)
        except ValueError:
            raise HTTPException(status_code=404)
        public = store.url(key)
        if public:
            return RedirectResponse(public, status_code=301, headers={"Cache-Control": CACHE_CONTROL})
        data = store.get(key)
        if data is None:
            raise HTTPException(status_code=404)
        return Response(data, media_type=content_type_for(key), headers={"Cache-Control": CACHE_CONTROL})

    return router
