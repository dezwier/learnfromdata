# lfd-feedback

The feedback endpoint: validates, limits per client, mails with Resend or SMTP. See [../SPEC.md](../SPEC.md).

```python
from lfd_feedback import router as feedback_router
app.include_router(feedback_router(), prefix="/api")  # reads FEEDBACK_* from the environment
```

Tests: `pip install -e '.[test]' && pytest`
