# Friends and social spec

Friend requests, friends and blocks between users. The shared code is [`lfd_social`](flutter/) for Flutter (relationship state, the API, the friend button logic and the request bar) and [`lfd-social`](python/) for the FastAPI backends. Reporting a user is [moderation](../moderation/SPEC.md); its sheet can block in the same step.

## States

One row per pair of users in the app's `user_user` table: `user_id1 < user_id2`, `relationship_type`, `action_user_id` (who sent the request, accepted it, or owns the block), `created_at`, `updated_at`. No row means `none`. Asking about yourself answers `self`.

| From | Action | To |
| --- | --- | --- |
| none | Send a request | `friend_pending` (you acted). They get a notification. |
| Their request | Send a request, or accept | `friend`. They get a notification. |
| Their request | Decline | none |
| Your request | Cancel | none |
| friend | Remove (either side) | none |
| any, not their block | Block | `blocked` (you own it). Ends a friendship or request. |
| Your block | Unblock | none |

Rules:

- No requests while either side blocks the other (409).
- A block belongs to whoever set it: the other user cannot take it over, unblock it, or block back (409).
- Sending a request to a friend changes nothing.
- Account deletion removes every row of the user (`relationships.delete_for_user`).
- `blocked_ids` lists users either side blocked, for apps that hide them from each other.

## Backend

```python
from lfd_social import Relationships
from lfd_social.fastapi import router

relationships = Relationships(UserUser, User, notify=notify_friend_event)  # notify(session, recipient, actor_id, event)
app.include_router(router(relationships, current_user=..., get_session=..., user_out=public_users), prefix="/api/v1")
```

`notify` runs before the commit, with `friend_request_received` or `friend_request_accepted`; the app adds its notification and checks the recipient's preference. `user_out(session, users)` returns the app's public user JSON.

| Route | |
| --- | --- |
| `GET /user-relationships/{user_id}` | `{target_user_id, relationship_type, action_user_id, created_at, updated_at}` |
| `POST /user-relationships/friend-request` `{target_user_id}` | Send |
| `POST /user-relationships/friend-request/{id}/accept`, `/reject`, `/cancel` | |
| `POST /user-relationships/friend/{id}/remove` | |
| `POST /user-relationships/block`, `/unblock` `{target_user_id}` | |
| `GET /user-relationships/friends/me` | Friend ids |
| `GET /user-relationships/friends/me/list?offset=&limit=` | Friends by username: `{entries: [{user, count, rank}], total, page, page_size, total_pages}` |

Every action answers with the new state. Errors: 400 (yourself), 404 (no such user or nothing to undo), 409 (blocked).

## App

```dart
final controller = RelationshipController(
  api: SocialApi(get: ..., post: ..., path: '/api/v1/user-relationships'), // the app's HTTP client
  userId: user.id,
  userName: '@${user.username}',
  strings: SocialStrings(...), // translations; English by default
)..load();

IconButton(icon: Icon(controller.icon), onPressed: () => controller.primary(context)); // when controller.hasPrimary
if (controller.showRequestBar()) FriendRequestBar(controller: controller, onDeclined: close);
```

`primary` sends a request, or cancels yours, removes a friend or lifts your block after a confirm dialog. The app keeps its own profile layout and friends list. Data layers import `package:lfd_social/api.dart` (no widgets).

## Status

| App | Flutter | Backend |
| --- | --- | --- |
| Talivo | `lfd_social` | `lfd-social` |
| Mesozoica | `lfd_social` | `lfd-social` |
