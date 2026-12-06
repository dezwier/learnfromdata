# Deploy: phone, App Store, Google Play

One script builds and releases every studio Flutter app the same way: [`deploy`](deploy), with the store steps in [`fastlane/Fastfile`](fastlane/Fastfile) and the CI in [`app-release.yml`](../../.github/workflows/app-release.yml).

```
make release            # 1.4.1 -> 1.4.2: to everyone (Android at once, iOS once Apple approves)
make release beta       # 1.4.1 -> 1.4.2: TestFlight and Play internal testing only
make release minor      # 1.4.1 -> 1.5.0   (also: major; combine with beta)

make phone              # release build, installed and started on the connected phone
make ios                # IPA for the App Store            -> build/ios/ipa/
make android            # App Bundle for Google Play       -> build/app/outputs/bundle/release/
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

## Release

`make release` runs `deploy bump`: on a clean `main` that is in sync with GitHub, it raises `version:` in `pubspec.yaml` (and its `+build` number by one), commits `Release 1.4.2`, tags `v1.4.2` (`v1.4.2-beta` for a beta) and pushes both. Ordinary pushes to `main` never release anything; only the tag does.

The tag starts the app's `release.yml`, which runs the shared workflow:

1. **Check:** the tag matches `pubspec.yaml`; picks production or beta; reads the release notes.
2. **Google Play** (Linux): builds the App Bundle and uploads it to production at 100%, or to internal testing for a beta.
3. **App Store** (macOS): signs with the certificates in the private `ios-certificates` repo (fastlane match creates them on the first run) and uploads to App Store Connect, where it shows up in TestFlight.
4. **App Store review** (Linux, production only): waits until Apple has processed the build, then submits it for review with automatic release.

Android and iOS run side by side; one failing doesn't stop the other. Follow a run in the app repo's **Actions** tab. A platform whose secrets aren't set is skipped.

**Release notes** ("What's new", both stores): `store/release_notes.txt` in the app repo. Edit it before `make release`; if it hasn't changed since the previous public release (betas don't count), the stores get "Bug fixes and improvements." Play gets it in English (en-US); the App Store in every language of the listing.

Screenshots and listing texts aren't touched: change those in the consoles.

## In each app

`.github/workflows/release.yml`:

```yaml
name: Release
on:
  push:
    tags: ["v*"]
jobs:
  release:
    uses: dezwier/learnfromdata/.github/workflows/app-release.yml@main
    with:
      directory: app
      bundle-id: ai.learnfromdata.talivo
      package-name: ai.learnfromdata.talivo
    secrets: inherit
```

and in the `Makefile` (with `release patch minor major beta` in `.PHONY`):

```make
DEPLOY ?= ../learnfromdata/shared/deploy/deploy

phone ios android:
	cd app && $(abspath $(DEPLOY)) $@

release:
	cd app && $(abspath $(DEPLOY)) bump $(filter patch minor major beta,$(MAKECMDGOALS))

patch minor major beta:
	@:
```

## One-time setup per app

The app must already exist in both stores, and its first Android upload must have been done by hand in Play Console. Then add these as **repository secrets** in the app repo: Settings > Secrets and variables > Actions (`https://github.com/dezwier/<app>/settings/secrets/actions`).

**Apple** (the same values for every app):

1. [App Store Connect > Users and Access > Integrations](https://appstoreconnect.apple.com/access/integrations/api): Team Keys, generate a key with **Admin** access (match needs it to create certificates). Download the `.p8` (only possible once).
   - `ASC_KEY_ID`: the key ID. `ASC_ISSUER_ID`: the issuer ID above the list. `ASC_KEY_P8`: the whole `.p8` file, including the BEGIN/END lines.
2. [Create a private, empty repo](https://github.com/new) named `ios-certificates` (once for all apps). Then a [fine-grained token](https://github.com/settings/personal-access-tokens/new) with access to only that repo, Contents: read and write.
   - `MATCH_GIT_TOKEN`: the token. `MATCH_PASSWORD`: a long password you make up; it encrypts the certificates. Keep it in your password manager.

The first iOS release creates an Apple Distribution certificate. Apple allows only a few per team; if it says the limit is reached, revoke an unused one in [Certificates](https://developer.apple.com/account/resources/certificates/list).

**Google Play** (one service account can serve every app):

1. In Google Cloud, [enable the Google Play Android Developer API](https://console.cloud.google.com/apis/library/androidpublisher.googleapis.com), then [create a service account](https://console.cloud.google.com/iam-admin/serviceaccounts) and add a JSON key to it.
2. [Play Console > Users and permissions](https://play.google.com/console/users-and-permissions): invite the service account's email, give it the app, with "Release to production…" and "Release apps to testing tracks".
   - `PLAY_SERVICE_ACCOUNT_JSON`: the whole JSON key file.
3. The upload key, from the app's `android/key.properties` on your Mac:
   - `ANDROID_KEYSTORE_BASE64`: `base64 -i <storeFile> | pbcopy`. `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`, `ANDROID_STORE_PASSWORD`: from `key.properties`.

**The app's keys:** `DART_DEFINES`: the contents of the Flutter folder's `.dart_defines.json`.

## Cost

Android and the review step run on Linux. The iOS build runs on macOS, which uses GitHub Actions minutes about ten times faster on private repos; public repos run free. One iOS build takes about 15 to 25 minutes.
