# Account spec

What every app (Talivo, Mesozoica, Cycle Travels, Encyclopia, and any new one) does for sign-in, the account, the profile and app settings. Each app keeps its own look. The behaviour below is the same everywhere.

The shared Flutter code is the [`lfd_account`](flutter/) package in this folder:

| Piece | What |
| --- | --- |
| `AccountController` | the Firebase logic: sign-in, linking, password, email, deletion |
| `SignInView` | the sign-in screen ([Sign-in screen](#sign-in-screen)) |
| `AccountSettingsSheet` | the settings sheet with `ProfileTab` and `AccountTab` ([Settings sheet](#settings-sheet)) |
| `AppSession`, `SessionStore`, `AccountApi` | the app's own session on the device and the account calls, on the app's `lfd_api` client ([Session](#session), [Backend](#backend)) |

Colours and text styles come from the app's theme, texts from `SignInStrings` and `AccountStrings` (English defaults; an app with translations maps its own). What stays the app's: its App tab, profile fields of its own, its user model, and what happens around sign-in (push, purchases, caches). The backend contract is in [Backend](#backend).

## Principles

1. **Firebase Auth holds every credential.** Passwords, Google and Apple live only in Firebase. The app database never stores a password hash or a list of linked providers.
2. **The app talks to Firebase for credentials.** Linking, unlinking, changing the password and changing the email happen in the client through `lfd_account`. The backend is not involved.
3. **The backend owns app data.** It turns a Firebase ID token into an app session, deletes the user's data, and deletes the account (app rows and the Firebase user).
4. **At least one sign-in method remains.** Unlinking the last method is not offered.

## Sign-in methods

| Method | Where | Firebase provider |
| --- | --- | --- |
| Email and password | all apps, all platforms | `password` |
| Google | all apps, all platforms | `google.com` |
| Apple | apps published on iOS, shown on iOS and macOS only | `apple.com` |

Firebase project setting: **one account per email address** (the default). Each app has its own Firebase project; never share one between apps.

## Sign-in screen

| Action | Behaviour |
| --- | --- |
| Sign in with email | Firebase email/password sign-in, then the session exchange. |
| Create account with email | Firebase creates the user, then the session exchange creates the app user. An email that already has an account signs in to it when the password is that account's, keeping its username; any other password: "This email already has an account, with another password or with Google or Apple. Sign in instead." |
| Forgot password | Firebase sends a reset email. The screen always says "If an account exists, we sent a link", so it does not reveal who is registered. |
| Continue with Google / Apple | One button signs in or creates the account, the same on both tabs (the Sign up tab's username is not used: a new account gets one from its email). Native picker on Android and iOS, popup on web. Cancelling is silent. |
| Email already used by another method | Message: "This email already has an account. Sign in with your original method, then link {provider} in Account settings." |

`SignInView(account: ...)` is this screen, the same in every app (Talivo's): a Sign in and a Sign up tab, each a card with the fields and a filled button; under it "Or continue with" and Google and Apple side by side, the same size and shape, where `account.isAvailable` says so: Google outlined with its four-colour G, Apple in black (white in dark mode) with the Apple logo and "Apple" (both logos drawn in the package); a link to the other tab. The tabs and the form keep their size and place when the keyboard comes up: the header above them gets smaller (down to a strip, room allowing) and what is under the form is covered first; nothing scrolls unless the screen is too low for the form itself. Forgot password asks for the email in a dialog, prefilled. The Sign up tab has Username, Email and Password. Only colours (the app's theme), texts and what is above the tabs differ:

| Option | |
| --- | --- |
| `saveUsername` | saves the Sign up tab's username once a new account is signed in (not when Sign up signed in to an existing one) (the app's profile endpoint). A refused username is said; the account stays, with the username the backend made, changeable in Profile. Without it the field is hidden |
| `onError`, `onNotice`, `errorMessage` | the app's toasts or snackbars; default a snackbar and `accountErrorMessage` |
| `onSignedIn` | after a sign-in that went through |
| `header`, `footer` | the app's logo above the tabs; a slot under each tab (the apps' debug quick logins) |
| `strings` | `SignInStrings` |

## Settings sheet

One sheet, opened from the profile screen or drawer, with three tabs in this order: **App**, **Profile**, **Account**. An app may add its own tabs after these (for example Integrations in Cycle Travels).

`AccountSettingsSheet(appTab: ..., profile: ProfileSettings(...), accountTab: AccountTab(...))` in `lfd_account` is this sheet: the handle, the title with a close button, the tabs (`extraTabs` after them) and the Profile tab's Save bar. It takes the height its bottom sheet gives it.

### App tab

| Setting | Values | Stored |
| --- | --- | --- |
| Appearance | Device, Light, Dark (default Device) | on the device |
| App-specific settings | for example map style, AI provider, languages | app decides |
| Legal links | Privacy policy, Terms, Account deletion policy | links |
| Sign out | ends the Firebase and the app session | |

### Profile tab

| Field | Rules |
| --- | --- |
| Avatar | one of the 24 shared avatars ([Avatars](#avatars)); no photo upload |
| Full name | optional, up to 100 characters |
| Username | required, 3 to 30 characters, `a-z 0-9 _ .`, unique; checked as you type (debounced 500 ms) |
| App-specific fields | for example bio and location in Cycle Travels |

Saved with one Save button (shown on this tab only) through the app's own profile endpoint, then the sheet closes with "Profile saved". `ProfileTab` in `lfd_account` lays it out: the avatar (tap it to open the picker), username, full name, then `extraFields`. Inside `AccountSettingsSheet` the sheet owns the fields: `ProfileSettings` gives the current values (`avatar` the stored id, `avatarSeed` the user id), `isUsernameAvailable` (for example `AccountApi.usernameAvailable`), `save` (gets the username and the avatar only when they changed, and the trimmed full name; throws to show an error) and the lengths (`usernameMaxLength`, default 30; Talivo and Mesozoica allow 50). Save is refused while the username is empty, too short or long, being checked or taken.

### Account tab

`AccountTab(account: ..., deleteDataBody: ...)` in `lfd_account`. The app gives what is its own: `header` (Talivo's subscription), `deleteDataBody` (what its data is), `onDataDeleted` (clear caches, reload), `onAccountDeleted`, `onMessage` (its toasts or snackbars; default a line at the top of the tab), `errorMessage` (its API errors) and `strings` (`AccountStrings`, for translations).

Sections in this order. Each has its own button, and one action runs at a time.

**Email.** Shows the current email. Changing it asks for the current password when the account has one (otherwise it re-confirms with Google or Apple), then Firebase sends a confirmation link to the new address. The email changes only when that link is opened; the app syncs it on the next session exchange. Message: "We sent a confirmation link to {email}."

**Password.**

| State | Shows | Action |
| --- | --- | --- |
| Account has a password | Current password, New password, Confirm | Re-authenticate with the current password, then update it in Firebase. |
| Account has no password (Google or Apple only) | New password, Confirm | Re-confirm with Google or Apple, then link a password to the account's email. |

Passwords need at least 8 characters.

**Sign-in methods.** One row per method the app supports that this device can use (or that is already linked): Password, Google, Apple (iOS apps). Each row shows Linked or Not linked with one button.

| Row state | Button |
| --- | --- |
| Not linked | **Link**: Google and Apple run their sign-in and link to this account. Password: **Add** shows the password fields, scrolls to them and puts the cursor in New password. |
| Linked, other methods remain | **Unlink**, after a confirm dialog. |
| Linked, the only method | No button; "Only method". |

If the Google or Apple account already belongs to another user: "This {provider} account is already used by another account."

**Danger zone.**

| Action | Confirm | Effect |
| --- | --- | --- |
| Delete data | type `DELETE DATA` | Deletes everything the user created in this app (progress, content, uploads). The account, sign-in methods and profile stay. |
| Delete account | type `DELETE` | Deletes all app data, the profile and the Firebase user. Signs out everywhere. Cannot be undone. |

Paid subscriptions (Talivo) are shown above the Email section and are not part of this spec.

With `hideCredentialsUntilPassword` (Mesozoica), an account without a password sees no Email or Password section until it taps **Add** on the Password row (App Store guideline 4: an Apple-only account is not asked for an email).

### Re-authentication

Firebase requires a recent sign-in for email, password and link changes. `lfd_account` handles this: it uses the current password when the user typed one, otherwise it re-confirms with Google or Apple, and retries once. Cancelling the re-confirmation cancels the change.

## Avatars

No app takes a photo upload: a profile picture is one of 24 shared avatars, abstract shapes in muted colours drawn in code (`lfd_account`, `avatars.dart`). Nothing a user shows of themselves needs moderating.

| | |
| --- | --- |
| Stored | the id (`a01` … `a24`) in the user's row, null until the user picks one |
| API | every user payload has `avatar`: the stored id, else `fallback_avatar(user id)` (FNV-1a over the id's UTF-8, modulo 24), so each user has a fixed one from the start. `PATCH /auth/update-profile` `{avatar}` takes only a known id (422 otherwise) |
| Phone | `LfdAvatar(id:, seed:, size:)` draws one anywhere a person is shown (the same fallback for a null or unknown id, with `seed` the user id); `AvatarPicker` is the grid; `ProfileTab` opens it when the avatar is tapped |

Ids are never renumbered or reused: new avatars get new ids at the end.

## Session

The app session the backend hands out lasts 7 days. The app renews it from Firebase, so someone using the app stays signed in, a stolen session expires within a week, and an email change reaches the app. Either at every launch with `AccountController.refreshSession()` (Talivo, Cycle Travels), or by re-exchanging a fresh Firebase ID token when the API answers 401 and retrying once (Mesozoica, Encyclopia). If Firebase no longer knows the user or the backend refuses, the app signs out. Offline it keeps the current session.

In `lfd_account`:

| | |
| --- | --- |
| `SessionStore(userKey: ...)` | the app's JWT (`auth_token`) and the user's JSON in shared preferences; the token also in memory for every request. A stored user without a token is dropped |
| `AccountApi(api, prefix: ...)` | the [Backend](#backend) calls on the app's `lfd_api` `ApiClient`: `exchange` (`POST /auth/firebase`; 409 and 401 become an `AccountException`), `usernameAvailable`, `updateProfile` (with `avatar`), `deleteData`, `deleteAccount` |
| `AppSession(store:, api:)` | `start(idToken)` for `AccountBackend.signedIn` (stores token and user), `end()` for `signedOut`, `refresh()` for `ApiClient(refresh:)` (a fresh Firebase token, re-exchanged; false only when Firebase says the user is gone or the backend refuses, it throws when nobody could say: no network, a time-out, a server error, and the session then stays), `endQuietly()` before the account is deleted |
| `AppSession.unauthorized` | for `ApiClient(onUnauthorized:)`: calls the app's `onExpired` (sign out, "Session expired"), except in the seconds after the session ended on purpose, when requests still in flight get 401s |
| `accountErrorMessage(error)` | one line for an `AccountException`, an `ApiException` (offline: "No connection") or anything else |

## Backend

Every backend implements these. New apps use these exact paths. Existing apps may keep older paths as aliases while old app versions are still in use.

| Method and path | Auth | Does |
| --- | --- | --- |
| `POST /auth/firebase` `{id_token}` | none | Verifies the Firebase ID token. Finds the user by Firebase uid, creating it if new. Syncs email from the token. Returns the app session and user. |
| `DELETE /account/data` | session | Deletes the user's app data and keeps the account. 204. |
| `DELETE /account` | session | Deletes all app rows and files for the user, then the Firebase user through the Admin SDK. 204 once the rows are gone; a Firebase failure is logged, and the leftover sign-in can only open a new, empty account. |

In `lfd-account` (Python):

| | |
| --- | --- |
| `firebase_router(...)` | `POST /auth/firebase` for the app's user model |
| `AppTokens(settings)` | the app session: `create(data)` signs a JWT with `secret_key`, `algorithm` and `access_token_expire_minutes` (`sub` is the user id), `verify(token)` gives the claims or None |
| `UserAuth(tokens, User, get_session, ...)` | the dependencies `current_user`, `optional_user`, `admin_user` (`is_admin`). The answers are the app's: `missing` (401, or Mesozoica's 403), the details, `WWW-Authenticate`, and `gateway(request, session)` for a user acting through another key (Talivo's admin gateway) |
| `account_router(current_user=, get_session=, delete_data=, delete_account=)` | `DELETE /account/data` and `DELETE /account`, 204; the app says what deleting means: its rows (committed) and files first, then `delete_user_after_rows`, which logs a Firebase failure instead of raising (Firebase first would lock out a user whose rows then fail: a new sign-in's email still belongs to the old row) |
| `username_router(model=, current_user=, get_session=)` | `GET /auth/check-username` |
| `AVATAR_IDS`, `check_avatar(value)`, `resolve_avatar(stored, user_id)` | the avatar ids; the validator for `PATCH /auth/update-profile`; what the API returns as the user's `avatar` |

The Profile tab's calls, which `AccountApi` also makes (Talivo and Mesozoica have them): `GET /auth/check-username?username=` gives `{available}`; `PATCH /auth/update-profile` `{username?, full_name?, avatar?, ...the app's own}` gives `{user}`.

Rules for `POST /auth/firebase`:

- The uid is the identity. Users are not matched by email, with two exceptions, both only when the token's email is verified and equal to the user's: a user created before the app moved to Firebase (no uid stored yet), and a user whose stored uid no longer exists in Firebase (the Firebase user was deleted, in the console or by another environment sharing the project, and the row stayed). The new uid is stored and the person signs in to their existing account. When Firebase cannot say whether the old uid exists, the sign-in is refused as below.
- Any other new uid whose email already belongs to a user returns 409 `{"code": "email_in_use"}`.
- Email from the token overwrites the stored email when it is verified and no other user has it. This is how an email change reaches the app.

Not part of the contract, and in none of the apps any more: password hashes, `/auth/login`, `/auth/register`, `/auth/link/*`, `/auth/linked-accounts`, unlinked-provider lists.

## Status

| App | Sign-in | Account tab | Backend contract |
| --- | --- | --- | --- |
| Talivo | **On `lfd_account`**, with `SignInView`, `AccountSettingsSheet` and `AppSession`. Password, Google, Apple | Spec | Spec. The admin web has no login: the learnfromdata gateway signs its calls |
| Mesozoica | **On `lfd_account`**, with `SignInView`, `AccountSettingsSheet` and `AppSession`. Password, Google, Apple | Spec; Apple-only accounts see no email or password fields until they link a password (App Store guideline 4) | Spec |
| Encyclopia | **On `lfd_account`**, with `SignInView`; its own session. Password, Google, Apple (Google and Apple need enabling in Firebase) | Spec | Spec |
| Cycle Travels | **On `lfd_account`**, with `SignInView`; its own sheet and session. Password, Google, Apple (iOS) | Spec; tabs App, Profile, Account, Integrations | Spec. Existing passwords were imported into Firebase (uid = profile id); the hash column is gone |

Update this table as each app moves onto `lfd_account`.

## Adding a new app

1. Create a Firebase project; enable Email/Password, Google, and Apple if the app ships on iOS.
2. Add `lfd_account` (see [flutter/README.md](flutter/README.md)): one `SessionStore`, `AccountApi` and `AppSession` on the app's `ApiClient`, and an `AccountBackend` whose four methods call them.
3. Implement the backend endpoints above (and `/auth/check-username`, `/auth/update-profile` for the Profile tab), with the user's `avatar` ([Avatars](#avatars)).
4. Show `SignInView` while signed out, and `AccountSettingsSheet` with the app's App tab and `AccountTab`. Show people with `LfdAvatar`.
