# lfd_app_update

Force update for the Learn from Data apps: see [../SPEC.md](../SPEC.md).

```yaml
dependencies:
  lfd_app_update:
    git:
      url: https://github.com/dezwier/learnfromdata.git
      path: shared/app_update/flutter
```

```dart
final appUpdate = AppUpdate(
  fetchPolicy: () => api.get('/config/app-version'), // the app's own client
  appStoreUrl: 'https://apps.apple.com/app/id…',     // null until the app is in the App Store
)..start();

MaterialApp(
  builder: (context, child) => AppUpdateGate(update: appUpdate, child: child!),
  …
);
```

`AppUpdateGate` takes `title`, `body` and `button` for translated texts.
