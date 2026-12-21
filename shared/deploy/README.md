# Deploy: phone, App Store, Google Play, backend

One script builds and releases every studio Flutter app the same way: [`deploy`](deploy), with the store steps in [`fastlane/Fastfile`](fastlane/Fastfile) the Google Play CI in [`app-release.yml`](../../.github/workflows/app-release.yml), and the App Store release on your Mac.

Three tiers, each fed by the one before: **`development`** (work lands; staging runs it), **`main`** (what you promoted; Railway production runs it), **the stores** (what you released, always taken from `main`).

```
make promote            # development -> main (runs CI on it first, waits for green); Railway production deploys it
make release            # main -> the stores, 1.4.1 -> 1.4.2 (Android at once, iOS once Apple approves)
make release beta       # 1.4.1 -> 1.4.2: TestFlight and Play internal testing only
make release minor      # 1.4.1 -> 1.5.0   (also: major; combine with beta)
make release ios        # App Store only   (or android: Google Play only; combine with beta)
../learnfromdata/shared/deploy/deploy ios-submit v1.4.2   # finish an App Store submission that was stopped

make promote status     # what development has that main lacks
make rollback SHA=abc123   # main (production) back to an earlier commit
make staging-refresh    # staging gets a scrubbed copy of production's data

make phone              # this checkout (development) as a release build against staging, on the connected phone
make phone-prod         # the main branch against production: what users have
make ios                # IPA for the App Store            -> build/ios/ipa/
make android            # App Bundle for Google Play       -> build/app/outputs/bundle/release/
```

Run these from the app repo's root. Each repo's Makefile `cd`s into its Flutter folder and calls `../learnfromdata/shared/deploy/deploy`, so the app repos must be checked out next to `learnfromdata`. If yours is somewhere else, pass `DEPLOY=/path/to/deploy`.

## What an app provides

- **`.dart_defines.json`** (gitignored) in the Flutter folder: the app's build-time keys, read with `String.fromEnvironment`. Copy **`.dart_defines.json.example`** (committed) and fill it in. The script refuses to build while a key is empty, unless its example value is `""`, which marks it optional. An app with no keys needs neither file.
- **`tool/prebuild.sh`** (optional, executable): app-specific steps that must run before every build, such as generated files or plugin patches.
- The production API URL as the default value of its `API_BASE_URL` define, so a plain release build talks to production, and its staging URL as `STAGING_API` in the Makefile.

The app reads its own version at run time, `AppVersion` in [`app_update/`](../app_update/SPEC.md); nothing is passed for it.

## Which API a build talks to

`development` runs on Railway's staging environment, the `main` branch on production ([Backend](#backend)). The builds follow:

| Build | API | For |
| --- | --- | --- |
| `make run-app` (debug), `make phone`, `make release beta` (TestFlight, Play internal testing) | staging | you and the testers: what is on `development` |
| `make phone-prod` (built from the `main` branch), `make release` (the stores), `make ios`, `make android` | production | everyone: what is promoted |

A phone build (`make phone`, `make phone-prod`) says the version of the newest release tag it contains, with that tag's build number (`deploy phone-version` prints it), so the app's Settings show what the stores have; `pubspec.yaml`'s version only when it is higher.

The app's `API_BASE_URL` define picks it: production by default, staging when the build gets `API_BASE_URL` (the Makefile passes `STAGING_API` for `make phone`; the release workflow passes the app's `staging-api` input for a beta). A beta build never becomes the public release: `make release` builds again, against production. So in the consoles, never promote a TestFlight or internal-testing build to the store by hand.

## Phone

`make phone` builds this checkout against staging. `make phone-prod` builds the `main` branch from GitHub against production, in a temporary checkout (with this checkout's `.dart_defines.json`, Android signing and `ios/Flutter/*.xcconfig` secrets copied in) that is removed afterwards, so app and API match what users have. Either picks the first real iPhone or Android phone that `flutter devices` lists (USB, or Wi-Fi once paired), installs a release build, starts it and exits. iPhones get it through `xcrun devicectl`, because `flutter run` launches through the debugger, which often fails over Wi-Fi. A locked phone gets the app installed but not opened. iOS builds (`make phone` and `make ios`) first delete the app's `build/ios`: frameworks an earlier build left there make Xcode fail with "'FLTFirebaseAuthPlugin' has different definitions in different modules". Each build is then a full Xcode build. To choose a device, call the script from the Flutter folder: `../../learnfromdata/shared/deploy/deploy phone <device-id>`.

A release build runs without a cable or a debugger and stays on the phone. Free-provisioning iOS builds expire after 7 days; with the paid team they do not.

## Release

A release is a tag and nothing else. `make release` tags what `main` holds on GitHub (what is live) and the stores get exactly that commit, whatever `development` has meanwhile; nothing is committed and no branch moves. A beta tags `development` instead: it goes to testers against staging, which runs `development`.

`make release` runs `deploy bump`, from any checkout of the app repo: it fetches the branch and the tags, picks the next version after the highest one released (`v1.4.1` → `v1.4.2`) and the next build number after the highest one any tag has had, and pushes the tag `v1.4.2` (`v1.4.2-beta` for a beta) with `build: 46` in its message. The builds take the version and build number from the tag (`--build-name`, `--build-number`), so `version:` in `pubspec.yaml` is never changed by a release: it only sets a floor (and local builds use it). Older tags, from before this, carry no `build:` line; their build number is the one in their `pubspec.yaml`. GitHub then releases Android, and the same command goes on to release iOS on your Mac. With `ios` or `android` the tag gets that store in it (`v1.4.2-ios`, `v1.4.2-android-beta`) and only that store gets it; the version still goes up for the app as a whole, so the other store simply skips that number. Ordinary pushes to `development` never release anything; only the tag does.

The tag starts the app's `release.yml`, which runs the shared workflow on GitHub (Linux):

1. **Check:** reads the tag's version and build number (`deploy tag-facts`); picks production or beta (a beta is built against the app's `staging-api`, [Which API](#which-api-a-build-talks-to)); reads the release notes.
2. **Google Play:** builds the App Bundle and uploads it to production at 100%, or to internal testing for a beta. Follow it in the app repo's **Actions** tab.

The App Store half runs on your Mac (`deploy ios-release <tag>`, which `make release` calls right after the push), because GitHub's macOS runners use Actions minutes ten times faster ([Cost](#cost)):

3. **Build:** the tag in a temporary checkout (with your checkout's `.dart_defines.json` and `ios/Flutter/*.xcconfig` copied in), signed with the certificates in the private `ios-certificates` repo (fastlane match, in a temporary keychain that is deleted afterwards), against the API of [Which API](#which-api-a-build-talks-to). It needs Xcode 26 or later and Homebrew's Ruby (`brew install ruby`); the gems go in `~/.cache/learnfromdata/bundle`. The bundle ID and staging API come from the app's `release.yml`.
4. **Upload** to App Store Connect, where it shows up in TestFlight. A beta stops here.
5. **App Store review** (production only): waits until Apple has processed the build (10 to 30 minutes), then submits it for review with automatic release. A previous version still waiting for review (or rejected) is withdrawn and the new build takes its place; one Apple is reviewing at that moment stops it, to run again once the outcome is in. Stopping the wait is safe: `deploy ios-submit <tag>` (from the app repo) does this step alone.

A failed iOS step says what to run again: `deploy ios-release <tag>` repeats the build and upload (Apple refuses a build number twice, so only if the upload didn't happen), `deploy ios-submit <tag>` only the submission.

**Release notes** ("What's new", both stores): `store/release_notes.txt` in the app repo. Edit it before `make release`; if it hasn't changed since the previous public release (betas don't count), the stores get "Bug fixes and improvements." Play gets it in English (en-US); the App Store in every language of the listing.

Screenshots and listing texts aren't touched: change those in the consoles.

## Backend

Railway's production environment deploys each app's **`main`** branch, not `development`. A push to `development` changes nothing users see (CI runs on it that night); `make promote` takes it live:

1. Fetches `development` and `main` from GitHub.
2. Refuses unless it is a fast-forward of `main`. Runs the app's CI on the commit (`nightly.yml` without Shared latest, [CI spec](../ci/SPEC.md#nightly-the-apps-ci-and-shared-latest)) and waits for it to pass: it tests only code that has not passed yet, so after a nightly run it takes about a minute. An older commit than `development`'s tip needs a passed nightly run of its own.
3. Plans the commit's [Railway services file](#railway-services) against production (`railway config plan`). A plan that fails, or that would delete anything, stops here: `main` stays put.
4. Lists the commits going out and pushes the commit to `main`. Every service in the project deploys it. The app services have no watch paths, so each deploys every push, whatever it touched: Railway then always runs the branch's own commit, which App Monitoring's Status checks.
5. Applies the Railway services file to production when its plan showed changes (`railway config apply`; Railway redeploys the services it changes).

`main` is never committed to: it only moves to commits already on `development`. Pass a commit to promote an older one than the tip (`deploy promote <sha>`). To go back, `make rollback SHA=<commit>` force-moves `main` to an earlier commit it held; Railway's "Redeploy" on an earlier deployment is quicker still. Then fix it on `development` and promote again. A rollback moves only the code: a Railway services change it should undo goes back with `railway config apply` from the older file.

### Railway services

Each repo declares its Railway services in **`.railway/railway.ts`** (Railway's Infrastructure as Code, which replaced `railway.toml`/`railway.json` on 2027-01-01): source and branch (`development` on staging, `main` on production, by `ctx.isEnvironment("staging")`), build, start and pre-deploy commands, healthcheck, cron schedule, replicas, limits, and the volumes the services mount. It is a *partial* (`export const partial = "<app>"`): it owns only what it lists. The database, domains and every variable stay in the dashboard (`variables: { managed: false }`). Taking a service or a volume out of the file deletes it on the next apply, a volume with its data. `project("<app>", { id: "<uuid>" })` pins the file to its Railway project; `.railway/package.json` pins the `railway` SDK the file imports (`npm ci` in `.railway`; `node_modules` is gitignored).

- **Production** follows `make promote` (above): planned before `main` moves, applied after.
- **Staging** applies by hand after a change to the file reaches `development`: `railway config plan --project <id> --environment staging`, then `railway config apply` with the same options (from the repo, after `npm ci` in `.railway`).
- **learnfromdata** has production only and no promote: after pushing a change to its file, apply it the same way with `--environment production`.

A change made in the dashboard to something the file declares is undone by the next apply: change the file instead. `railway config plan` with nothing to change says "already up to date".

### Staging

Each app has a Railway **`staging`** environment that deploys `development`, so a change runs against a real backend before it is promoted. It is a duplicate of production (Railway: new environment, duplicate from production) with these changes, all made in staging only:

- every app service's source branch set to `development` (as a staged change scoped to staging: a live branch change applies to every environment);
- its own Postgres, which `${{database.DATABASE_URL}}` resolves to on its own; check no variable hardcodes a production URL;
- its own `SECRET_KEY` (a copied key would let a token staging issues sign in to production as whoever has that user id there);
- its own media bucket, `<app>-media-staging`: private (no `MEDIA_PUBLIC_URL`, the API serves the files), with one R2 token (Object Read & Write, the `-staging` buckets only, no IP filter: Railway's outgoing addresses change). `python3 staging_media_keys.py` asks for that token and sets it on every staging service whose production twin has a bucket;
- `ENVIRONMENT=staging` (Sentry needs nothing: it reports each service under its Railway environment's name), and the API on Serverless (it sleeps when idle; workers that poll the database don't);
- the app's API URL a build define with production as the default, so release builds never reach staging, and `make run-app` (Mesozoica: `make run-flutter`) passing the staging URL.

**A real test runs on real data.** The environments never share writes: production holds what users do, staging what you test. `make staging-refresh` (`deploy staging-refresh`) replaces staging with a copy of production:

1. `pg_dump` in production's Postgres container and `pg_restore` in staging's, through `railway ssh` (no public database port); the dump sits in a private temp folder on the machine that runs it and is deleted after.
2. The app's `scripts/staging_scrub.sql` runs on the copy before anything uses it: device tokens (no push to real phones), third-party OAuth tokens (Cycle Travels' Strava accounts) and queued `lfd_jobs` go. Users, emails and Firebase ids stay, so you sign in as yourself. A failing scrub stops the refresh and says so.
3. The media bucket is mirrored into the staging bucket ([`staging_media.py`](staging_media.py), each environment with its own token), and listed volume folders are copied (Mesozoica's `/data` images).
4. The API redeploys, so the migrations on `development` run on the copy: the migration is tested on production's data before it reaches production.

New tables that hold anything reaching a person (tokens, webhooks, outgoing messages) belong in the app's scrub.

**Every Monday at 03:00 UTC it runs by itself**, for every app with a backend in `apps.json`: [`staging-refresh.yml`](../../.github/workflows/staging-refresh.yml) runs each app's `make staging-refresh` on a GitHub runner, with the app's `development` checkout (its scrub file). So what you test on staging is gone on Monday morning; `make staging-refresh` by hand still works in between, and the workflow's "Run workflow" button takes one app's slug. It needs the repo secret `RAILWAY_API_TOKEN` (a Railway workspace token). `railway ssh` needs an SSH key registered with Railway: each run makes one, registers it with the token and removes it afterwards; if Railway refuses that, register a key by hand and store its private half as `RAILWAY_SSH_KEY`. The repos are public and so is the run's log: it shows progress only.

**Staging does not fill data on a schedule.** A scheduled job that fills data through a paid API (Talivo's prefills, Encyclopia's `ranking_daily`) is switched off in the app's scrub (`lfd_cron_settings`, the admin's own setting): the next refresh brings production's data anyway, and running it on staging pays for the same work twice. To test such a job, switch it on in staging's admin (Ops); a refresh switches it off again. A new job of that kind goes into the scrub too.

Promote first, then `make release` (it releases what `main` holds): the new app finds its API live, and the apps already on phones keep working because a promoted change only adds (new endpoints, new optional fields; removing something waits until the minimum version in `app_update` is past the apps that used it).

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

and in the `Makefile` (with `release patch minor major beta secrets shared` in `.PHONY`):

```make
DEPLOY ?= ../learnfromdata/shared/deploy/deploy

# In `make release ios|android` those words pick the store; they don't build.
phone ios android:
	$(if $(filter release,$(MAKECMDGOALS)),@:,cd app && $(abspath $(DEPLOY)) $@)

release:
	cd app && $(abspath $(DEPLOY)) bump $(filter patch minor major ios android beta,$(MAKECMDGOALS))

patch minor major beta:
	@:

secrets:
	cd app && $(abspath $(DEPLOY)) secrets

# Every learnfromdata package on the latest commit (make shared status: which commits are in use).
shared:
	$(abspath $(DEPLOY)) shared $(filter status,$(MAKECMDGOALS))

status:
	@:
```

## Shared packages at one commit

An app takes every learnfromdata package from the same commit: the Python pins (`…/archive/<commit>.tar.gz`) and a `ref:` on each Flutter git dependency. `make shared` (it runs `deploy shared`) moves them all to learnfromdata's `main` on GitHub, so push a change to `shared/` first; `deploy shared <commit>` picks another. It runs `flutter pub get` but commits nothing: run the tests, then commit. Each app's nightly Shared latest check ([CI spec](../ci/SPEC.md#nightly-the-apps-ci-and-shared-latest)) runs its CI on learnfromdata's newest main, so a green one there means the app's tests already passed on that commit. `make shared status` lists the commits in use and fails when there is more than one.

## One-time setup

The app must already exist in both stores, and its first Android upload must have been done by hand in Play Console. The release secrets then come from files on your Mac: `make secrets` in the app repo (it runs `deploy secrets`) sets them as repository secrets on GitHub and prints only their names. What it can't find it skips, so Android can go first and iOS later. Run it again whenever a file changes. The same App Store Connect and Google Play keys also go on App Monitoring, which reads what the stores have of each app (its Status view): `deploy monitoring-secrets` (from anywhere; needs the [Railway CLI](https://docs.railway.com/cli), logged in) sets them on `private-platform` as base64, without printing them.

Files shared by every app go in `~/.config/learnfromdata/deploy/` (never in a repo):

| File | What | Where from |
| --- | --- | --- |
| `asc.env` | `ASC_KEY_ID=…` and `ASC_ISSUER_ID=…` | [App Store Connect > Integrations](https://appstoreconnect.apple.com/access/integrations/api): Team Keys, a key with **Admin** access (match needs it to create certificates). The issuer ID is above the list. |
| `AuthKey_<id>.p8` | that key's private key | the Download button next to it (possible only once) |
| `match.env` | `MATCH_GIT_TOKEN=…`; `MATCH_PASSWORD` is added on first run | a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for only the private repo `dezwier/ios-certificates`, Contents: read and write. The password encrypts the certificates: keep the file. |
| `play.json` | the Google service account's JSON key | [Enable the Play Android Developer API](https://console.cloud.google.com/apis/library/androidpublisher.googleapis.com), [create a service account](https://console.cloud.google.com/iam-admin/serviceaccounts) with a JSON key, then in [Play Console > Users and permissions](https://play.google.com/console/users-and-permissions) invite its email with "Release to production…" and "Release apps to testing tracks" for each app. |

Per app, in its Flutter folder (gitignored): `android/key.properties` with the upload keystore it names, and `.dart_defines.json`.

The first iOS release creates an Apple Distribution certificate. Apple allows only a few per team; if it says the limit is reached, revoke an unused one in [Certificates](https://developer.apple.com/account/resources/certificates/list).

## Cost

Only Android runs on GitHub (Linux, about 10 minutes a release). iOS builds, uploads and waits for Apple on your Mac: on GitHub, macOS uses Actions minutes about ten times faster on private repos (a release cost 150 to 250 of the 2,000 free minutes a month), and the wait for Apple's processing sat idle on a runner. Public repos run free.
