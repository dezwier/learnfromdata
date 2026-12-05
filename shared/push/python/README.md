# lfd-push

Backend side of [`../SPEC.md`](../SPEC.md): device tokens and Firebase Cloud Messaging.

```python
from lfd_push import DeviceTokens

tokens = DeviceTokens(UserDeviceToken)  # the app's SQLModel/SQLAlchemy model
app.include_router(tokens.router(current_user=get_current_user, get_session=get_session), prefix="/api/v1/auth")
tokens.notify(session, user.id, title="Talivo", body="Cards are due", data={"type": "cards_due"}, badge=3)
```

Install: `lfd-push[fastapi] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/push/python`, next to `lfd-account`.
