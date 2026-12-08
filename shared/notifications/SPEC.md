# Notifications spec

How the apps (Talivo, Mesozoica, and any new one) notify users: push messages to the phone, and the in-app inbox behind the bell. The shared code is [`lfd_notifications`](flutter/) for Flutter and [`lfd-notifications`](python/) for the FastAPI backends. Each app keeps what to send, when, how an item looks and what a tap opens.

## Push

### Delivery

Firebase Cloud Messaging, through the app's own Firebase project (the one it signs in with, see [`../account/SPEC.md`](../account/SPEC.md)). iOS needs the app's APNs key uploaded in that Firebase project. Web gets no push; it shows in-app notifications only.

### App

| When | Call |
| --- | --- |
| `main()`, after `Firebase.initializeApp` | `await LfdPush.setUp()`: background handler, Android 13+ permission, no system banner while the app is open on iOS |
| Signed in (after sign-in, and at launch with a session) | `LfdPush.register((token, platform) => api.post('/api/v1/auth/device-token', ...))`: asks permission on iOS, posts the token now and whenever FCM rotates it |
| Signed out | `LfdPush.unregister()` |
| Message while the app is open | `LfdPush.onForeground`: the message data; the app refreshes its notification list or shows its own UI |
| Notification tapped | `LfdPush.onOpen()`: the data of the tap that launched the app, then every later tap; the app opens the right screen |

### Backend

Table `user_device_token`: `id`, `user_id`, `token` (unique), `platform` (`android`, `ios`, `web`), `created_at`, `last_used_at`. The app owns the model and migration; `DeviceTokens(model)` works on it.

| | |
| --- | --- |
| `POST /api/v1/auth/device-token` `{token, platform}` | `app.include_router(tokens.router(current_user=..., get_session=...), prefix="/api/v1/auth")`. A token already stored for another user moves to this one (the device changed hands). 204. |
| Send | `tokens.notify(session, user_id, title=, body=, data={"type": ...}, badge=)`: every device of the user; tokens FCM reports gone are deleted. Data values are sent as strings. |
| Badge only | `tokens.sync_badge(session, user_id, unread)`: silent, after the user read notifications in the app. |
| Account deletion | `tokens.delete_for_user(session, user_id)` in the deletion transaction. |

Every message's data has a `type` (for example `cards_due`, `site_discovered`); the app routes on it. Preferences (which types a user wants) are the app's own columns, checked before `notify`.

Firebase Admin comes from `lfd-account` (`FIREBASE_SERVICE_ACCOUNT_JSON`). Without it nothing is sent and nothing fails.

## In-app inbox

Table `user_notification`, owned by the app: `id`, `user_id` (recipient), `type`, `actor_user_id` (who caused it, nullable), `read`, `created_at`, plus the app's own columns (a topic, a site). Newest first.

```python
inbox = Inbox(UserNotification, User, describe=topic_names, tokens=device_tokens, badge=count_shown_unread)
app.include_router(inbox_router(inbox, current_user=..., get_session=..., view=hide_turned_off), prefix="/api/v1")
inbox.add(session, recipient_id, "friend_request_received", actor_user_id=me)  # joins the caller's commit
```

| Route | |
| --- | --- |
| `GET /notifications` | `{notifications: [{id, type, actor_user_id, actor_username, read, created_at, ...describe}], ...view extras}` |
| `PATCH /notifications/{id}/read` | `{ok: true}`; 404 missing, 403 someone else's |
| `POST /notifications/read-all` | `{ok: true, marked}` |

Reading updates the app icon badge with a silent push (`badge(session, user_id)`, default: every unread row); `inbox.badge_count(session, user_id)` is the same count for a push's `badge=`. `view(session, user, rows)` hides rows (types the user turned off) and adds top-level fields. Account deletion: `inbox.delete_for_user` (notifications to the user and ones the user caused).

In the app, `InboxController<T>` holds the list: the cached list at once (`hydrate`), then a refresh; unread counts for the app icon (`onUnread`) and for the bell (`unreadCountForBadge`, cleared when the panel opens); optimistic mark read, retried on the next refresh when offline; mark all read in one request. The app's item class implements `InboxEntry` (`id`, `read`).

### The bell

`InboxBell<T>` is the bell and its panel: the unread count on the icon (`unreadCountForBadge`), and a tap opens a 320-wide panel below it with "Mark all as read" (while anything shown is unread), the items, a spinner on the first load and an empty state. Opening it refreshes the inbox and clears the bell. Tapping an item marks it read, closes the panel, then calls the app's `onTap`, where the app opens the right screen.

```dart
InboxBell<UserNotificationItem>(
  inbox: notifications,                              // the app's InboxController
  userId: () => auth.currentUser?.id,                // for the refresh on open
  tile: (context, item) => switch (item.type) {      // what a row says; null leaves it out
    'friend_request_received' => InboxTile(icon: Icons.person_add_alt_1_outlined,
        title: '${item.actorUsername} sent you a friend request', subtitle: 'Tap to review', time: item.createdAt),
    _ => null,
  },
  sort: (a, b) => b.createdAt.compareTo(a.createdAt),
  onTap: (item) => openScreenFor(item),
  markReadOnTap: (item) => !item.isCelebration,      // default: always
)
```

The app gives the words (`markAllReadLabel`, `emptyLabel`, each row's title and subtitle) and the look: colours from its `Theme`, text sizes through `InboxPanelStyle` (defaults: the `TextTheme`), and the button. The default button is an `IconButton` with a `Badge` count (`iconColor`, `badgeColor`, `badgeTextColor`); `button: (context, unread) => ...` draws the app's own, with an `InboxUnreadDot` while there is unread. An unread row has a primary-coloured icon and a bold title; under the icon is the time (`HH:mm`).

Refresh the inbox when a push arrives in the foreground (`LfdPush.onForeground`) and when the app resumes.

## Status

| App | Flutter | Backend |
| --- | --- | --- |
| Talivo | `lfd_notifications` (push, inbox, bell) | `lfd-notifications` (push, inbox) |
| Mesozoica | `lfd_notifications` (push, inbox, bell) | `lfd-notifications` (push, inbox) |
