# App version and force update

Every app shows its real installed version, and can stop old versions from running, so a backend can retire endpoints that old versions still call.

## Installed version

```dart
await AppVersion.load();   // once, before runApp; never throws
Text('Version ${AppVersion.label}');   // "1.4.6 (50)"
```

`AppVersion.version` ("1.4.6"), `.build` ("50") and `.label` come from the installed app itself (Info.plist, the Android manifest, the web's version.json), which the build fills from `version:` in `pubspec.yaml`. So every build is right, however it was made; nothing is passed at build time. Crash reports need nothing either: Sentry names the release `<package>@<version>+<build>` from the same place ([`errors/`](../errors/SPEC.md)).

## Backend

`GET {api}/config/app-version`, public (no session, no key beyond what every request of the app already sends):

```json
{"min_app_version": "1.4.0"}
```

- `min_app_version`: the oldest version that may run, `x.y.z`. Empty or `0.0.0` blocks nothing.
- It is an admin setting in every app: `min_app_version()` from [`config/`](../config/SPEC.md), on the admin's Config page. Its default is the `MIN_APP_VERSION` env var (Talivo: `1.3.0` in code); unset blocks nothing.
- Raise it only once the new version is live in both stores; a store review can take days.

## App

The Flutter package [`lfd_app_update`](flutter/) does the rest:

- It compares the installed version (`version:` in `pubspec.yaml`, without the build number) with `min_app_version`, number by number: `1.3.9 < 1.4.0`, and `1.4` equals `1.4.0`.
- It checks at launch and each time the app comes back to the foreground.
- While the installed version is older, a full-screen "Update required" page covers the app, and its button opens the App Store or Google Play.
- It fails open: no network, a server error or a missing endpoint blocks nothing. Only a successful answer can block.
- Web builds are never blocked; they are always current.

To force an update: ship version x.y.z to both stores, wait until both have it live, then set **Minimum app version** to x.y.z on the app's Config page (`private.learnfromdata.ai/admin/<app>/`). Every API process serves it within a minute.
