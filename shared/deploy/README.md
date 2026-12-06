# Deploy: phone, TestFlight, Google Play

One script builds and releases every studio Flutter app the same way: [`deploy`](deploy).

```
make phone      # release build, installed and started on the connected phone
make ios        # IPA for TestFlight / App Store   -> build/ios/ipa/
make android    # App Bundle for Google Play       -> build/app/outputs/bundle/release/
```

Run these from the app repo's root. Each repo's Makefile `cd`s into its Flutter folder and calls `../learnfromdata/shared/deploy/deploy`, so the app repos must be checked out next to `learnfromdata`. If yours is somewhere else, pass `DEPLOY=/path/to/deploy`.

## What an app provides

- **`.dart_defines.json`** (gitignored) in the Flutter folder: the app's build-time keys, read with `String.fromEnvironment`. Copy **`.dart_defines.json.example`** (committed) and fill it in. The script refuses to build while a key is empty, unless its example value is `""`, which marks it optional. An app with no keys needs neither file.
- **`tool/prebuild.sh`** (optional, executable): app-specific steps that must run before every build, such as generated files or plugin patches.
- The production API URL as the default value of its `API_BASE_URL`-style define, so a plain release build talks to production. Local development passes the localhost URL explicitly.

The script also passes `APP_VERSION`, the `version:` from `pubspec.yaml` without the build number.

## Phone

`make phone` picks the first real iPhone or Android phone that `flutter devices` lists (USB, or Wi-Fi once paired), installs a release build, starts it and exits. iPhones get it through `xcrun devicectl`, because `flutter run` launches through the debugger, which often fails over Wi-Fi. A locked phone gets the app installed but not opened. To choose a device, call the script from the Flutter folder: `../../learnfromdata/shared/deploy/deploy phone <device-id>`.

A release build runs without a cable or a debugger and stays on the phone. Free-provisioning iOS builds expire after 7 days; with the paid team they do not.

## Stores

- **iOS:** `make ios`, then upload `build/ios/ipa/*.ipa` with Transporter, or run `xcrun altool`. Bump `version:` in `pubspec.yaml` first; App Store Connect refuses a build number it has already seen.
- **Android:** `make android`, then upload the `.aab` in Play Console. Signing uses the app's `android/key.properties` (gitignored) where it has one.
