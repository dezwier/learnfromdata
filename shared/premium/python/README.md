# lfd-premium

Backend side of [`../SPEC.md`](../SPEC.md).

```python
from lfd_premium import StoreConfig, Subscriptions

subscriptions = Subscriptions(Subscription)  # the app's model
config = StoreConfig.from_env({"talivo_premium_monthly", "talivo_premium_yearly"})
app.include_router(subscriptions.router(config=config, current_user=..., get_session=..., respond=...), prefix="/api/v1")
subscriptions.is_active(session, user.id)
```

Install: `lfd-premium[fastapi] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/premium/python`.
