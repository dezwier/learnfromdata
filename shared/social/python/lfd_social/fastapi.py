"""The ``/user-relationships`` router."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from lfd_social.relationships import Relationships, SocialError


class TargetBody(BaseModel):
    target_user_id: int


class RelationshipOut(BaseModel):
    target_user_id: int
    relationship_type: str
    action_user_id: Optional[int] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


def router(
    rel: Relationships,
    *,
    current_user: Callable,
    get_session: Callable,
    user_out: Callable[[Any, list], list],
    prefix: str = "/user-relationships",
) -> APIRouter:
    """Relationship state, friend requests, blocks and the friends list.

    ``user_out(session, users)`` turns user rows into the app's public user JSON,
    in order. The friends list keeps the leaderboard shape the apps already parse:
    ``{entries: [{user, count: 0, rank}], total, page, page_size, total_pages}``.
    """
    r = APIRouter(prefix=prefix, tags=["user-relationships"])

    def run(action: Callable, session, me, other) -> dict:
        try:
            return action(session, me, other).as_dict()
        except SocialError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @r.get("/friends/me", response_model=list[int])
    def my_friend_ids(user=Depends(current_user), session=Depends(get_session)):
        return rel.friend_ids(session, user.id)

    @r.get("/friends/me/list")
    def my_friends(
        offset: int = Query(0, ge=0),
        limit: int = Query(5, ge=1, le=100),
        user=Depends(current_user),
        session=Depends(get_session),
    ):
        users, total = rel.friends(session, user.id, offset=offset, limit=limit)
        return {
            "entries": [
                {"user": out, "count": 0, "rank": offset + i}
                for i, out in enumerate(user_out(session, users), start=1)
            ],
            "total": total,
            "page": offset // limit + 1,
            "page_size": limit,
            "total_pages": (total + limit - 1) // limit,
        }

    @r.get("/{target_user_id}", response_model=RelationshipOut)
    def get_state(target_user_id: int, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.state, session, user.id, target_user_id)

    @r.post("/friend-request", response_model=RelationshipOut)
    def send(body: TargetBody, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.send_request, session, user.id, body.target_user_id)

    @r.post("/friend-request/{target_user_id}/accept", response_model=RelationshipOut)
    def accept(target_user_id: int, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.accept, session, user.id, target_user_id)

    @r.post("/friend-request/{target_user_id}/reject", response_model=RelationshipOut)
    def reject(target_user_id: int, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.reject, session, user.id, target_user_id)

    @r.post("/friend-request/{target_user_id}/cancel", response_model=RelationshipOut)
    def cancel(target_user_id: int, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.cancel, session, user.id, target_user_id)

    @r.post("/friend/{target_user_id}/remove", response_model=RelationshipOut)
    def remove(target_user_id: int, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.remove_friend, session, user.id, target_user_id)

    @r.post("/block", response_model=RelationshipOut)
    def block(body: TargetBody, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.block, session, user.id, body.target_user_id)

    @r.post("/unblock", response_model=RelationshipOut)
    def unblock(body: TargetBody, user=Depends(current_user), session=Depends(get_session)):
        return run(rel.unblock, session, user.id, body.target_user_id)

    return r
