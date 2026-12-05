# lfd-errors

Sentry for the FastAPI backends, errors only. See [`../SPEC.md`](../SPEC.md).

```
lfd-errors @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/errors/python
```

```python
import lfd_errors
lfd_errors.init(settings.sentry_dsn, app="mesozoica-api")
```
