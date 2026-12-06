# Deploy: one command from version bump to the stores

## Why

Releasing a studio app is tedious and manual: build on the Mac, upload in Transporter and Play Console, type release notes, submit for review. The goal is that a release is one command, and everything after it happens in GitHub Actions. All release logic lives in one shared module, `shared/deploy/`, so every app gets the same flow.

## Goals

- `make release` in an app repo: bump the version, tag, push. CI then builds both apps, uploads them and puts them live.
- Production by default: Android to 100% of users at once; iOS submitted for review and released automatically when Apple approves.
- Testers-only stays one word away: `make release beta` goes to TestFlight and Play's internal testing track.
- Day-to-day pushes to main don't release anything. Branches stay as they are.
- `make phone`, `make ios` and `make android` keep working locally, from the same module.

## Non-goals (this version)

- Screenshots and store listing texts: they stay as they are in the stores.
- Creating new apps in the stores, privacy/data-safety questionnaires: manual, once per app (the APIs don't offer them).
- Gradual rollouts and a separate "promote to production" step. Can be added later as a workflow input.

## Anti-goals

- A release triggered by an ordinary push to main.
- Per-app release scripts or Fastfiles: an app only gives its identifiers and secrets.
- Signing keys or passwords in any repo, even encrypted in a public one.

## Approaches considered

1. **Tag-triggered CI (picked).** `make release` tags `v1.4.2`; the tag starts the app's release workflow, which calls one shared workflow. No branch changes, every release marked in history.
2. **Release branch.** Merging main into `release` deploys. An extra branch to keep in sync; only pays off with parallel hotfixes. Rejected.
3. **Every push to main.** Too many builds; macOS minutes cost ~10x Linux on private repos; floods TestFlight. Rejected.

Also decided: build and submit with **fastlane** (the standard for both stores), iOS signing with **fastlane match** (certificates created once by CI, kept encrypted in a private repo, shared by all apps of the team).

## How it works

### In the app repo

- `make release [patch|minor|major] [beta]` runs `shared/deploy/deploy bump`. It checks the tree is clean and on main, raises `version:` in `pubspec.yaml` (patch by default) and its build number by one, commits `Release 1.4.2`, tags `v1.4.2` (or `v1.4.2-beta`) and pushes both.
- `.github/workflows/release.yml` (about 15 lines): on a `v*` tag, calls `dezwier/learnfromdata/.github/workflows/app-release.yml@main` with the Flutter folder, the iOS bundle ID and the Android package name, and passes secrets through.
- `store/release_notes.txt` (optional): the "What's new" text for both stores. Missing or unchanged since the previous tag: "Bug fixes and improvements."

### Shared workflow `app-release.yml`

1. **check** (Linux): the tag matches `pubspec.yaml`; decides production or beta from the tag; reads the release notes.
2. **android** (Linux): checks out the app next to learnfromdata, writes `.dart_defines.json`, the keystore and `key.properties` from secrets, runs `deploy android`, then fastlane `supply`: production track, completed, 100% (beta: internal track).
3. **ios** (macOS): same checkout and defines; fastlane `match` (readonly) installs the distribution certificate and profile, switches Runner to manual signing in the CI checkout only, runs `deploy ios`, uploads the IPA to App Store Connect without waiting.
4. **ios-submit** (Linux, production only): waits for Apple to finish processing the build, then fastlane `deliver`: creates the version, sets the release notes, submits for review with automatic release. Waiting happens here so it doesn't burn macOS minutes.

Android and iOS run in parallel; one failing doesn't stop the other.

### Shared module `shared/deploy/`

- `deploy`: the single script. `phone`, `ios`, `android` (today's `shared/release/release`, moved) and `bump`.
- `fastlane/Fastfile` + `Gemfile`: lanes `android_upload`, `ios_upload`, `ios_submit`, `ios_certificates` (one-time, creates the match certificates).
- `README.md`: usage, and the one-time checklist per app with links.
- `shared/release/release` stays as a two-line forwarder until the other three apps' Makefiles point at `shared/deploy`.

### Secrets (GitHub repo secrets, per app repo)

| Secret | What |
| --- | --- |
| `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8` | App Store Connect API key (Admin role, so match can create certificates) |
| `MATCH_PASSWORD` | encrypts the certificates repo |
| `MATCH_GIT_TOKEN` | fine-grained token with read/write on the private `dezwier/ios-certificates` repo |
| `PLAY_SERVICE_ACCOUNT_JSON` | Google Cloud service account with release rights in Play Console |
| `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`, `ANDROID_STORE_PASSWORD` | upload key |
| `DART_DEFINES` | contents of the app's `.dart_defines.json` |

## Constraints

- App records must already exist in both stores (true for Talivo); Play's first upload must be manual.
- Flutter 3.38.5, same as the CI workflows.
- Release jobs never run on pull requests or forks.

## First app: Talivo

Release workflow, Makefile `release` target, `store/release_notes.txt`. Also fixes `tool/prebuild.sh`, which still calls the removed `sync_policy_docs.dart`, so `make ios` and `make android` fail today.

## Builder's calls (mine, can be changed)

- Build number lives in `pubspec.yaml` and goes up with every bump, beta or not; no CI-side numbering.
- A beta bumps the patch version like a production release.
- Release notes are one text for all languages.
- Talivo first; Mesozoica, Encyclopia and Cycle Travels follow by adding the same workflow and secrets.
