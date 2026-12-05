# lfd_notifications

Flutter side of [`../SPEC.md`](../SPEC.md).

```dart
await LfdPush.setUp();                                  // main()
LfdPush.register((token, platform) => api.post('/api/v1/auth/device-token',
    body: {'token': token, 'platform': platform}));     // when signed in
LfdPush.onForeground.listen((data) { ... });            // message while open
LfdPush.onOpen().listen((data) { ... });                // notification tapped
```
