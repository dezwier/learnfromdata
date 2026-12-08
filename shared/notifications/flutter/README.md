# lfd_notifications

Flutter side of [`../SPEC.md`](../SPEC.md).

```dart
await LfdPush.setUp();                                  // main()
LfdPush.register((token, platform) => api.post('/api/v1/auth/device-token',
    body: {'token': token, 'platform': platform}));     // when signed in
LfdPush.onForeground.listen((data) { ... });            // message while open
LfdPush.onOpen().listen((data) { ... });                // notification tapped
```

The inbox and its bell:

```dart
final inbox = InboxController<Item>(api: InboxApi(get: ..., patch: ..., post: ...), parse: Item.fromJson,
    toJson: (i) => i.toJson(), withRead: (i) => i.copyWith(read: true));
InboxBell<Item>(inbox: inbox, tile: (context, item) => InboxTile(...), onTap: (item) => ...);
```
