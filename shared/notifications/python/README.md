# lfd-notifications

Backend side of [`../SPEC.md`](../SPEC.md): device tokens, Firebase Cloud Messaging, the in-app inbox.

```python
from lfd_notifications import DeviceTokens, Inbox
from lfd_notifications.inbox import router as inbox_router

tokens = DeviceTokens(UserDeviceToken)  # the app's SQLModel/SQLAlchemy model
app.include_router(tokens.router(current_user=get_current_user, get_session=get_session), prefix="/api/v1/auth")
tokens.notify(session, user.id, title="Talivo", body="Cards are due", data={"type": "cards_due"}, badge=3)

inbox = Inbox(UserNotification, User, tokens=tokens)
app.include_router(inbox_router(inbox, current_user=get_current_user, get_session=get_session), prefix="/api/v1")
```

Install: `lfd-notifications[fastapi] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/notifications/python`, next to `lfd-account`.
