# lfd_errors

Sentry for the Flutter apps, errors only. See [`../SPEC.md`](../SPEC.md).

```yaml
lfd_errors:
  git:
    url: https://github.com/dezwier/learnfromdata.git
    path: shared/errors/flutter
```

```dart
await LfdErrors.run(app, dsn: _sentryDsn, release: 'mesozoica-app@$appVersion');
```
