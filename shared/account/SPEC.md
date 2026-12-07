# Account spec

What every app (Talivo, Mesozoica, Cycle Travels, Encyclopia, and any new one) does for sign-in, the account, the profile and app settings. Each app keeps its own look. The behaviour below is the same everywhere.

The shared Flutter code is the [`lfd_account`](flutter/) package in this folder: `AccountController` for the logic, and the `AccountTab` and `ProfileTab` widgets for the settings sheet. The sign-in screen and the sheet around the tabs stay each app's own. The backend contract is in [Backend](#backend).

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
| Create account with email | Firebase creates the user, then the session exchange creates the app user. |
| Forgot password | Firebase sends a reset email. The screen always says "If an account exists, we sent a link", so it does not reveal who is registered. |
| Continue with Google / Apple | One button signs in or creates the account. Native picker on Android and iOS, popup on web. Cancelling is silent. |
| Email already used by another method | Message: "This email already has an account. Sign in with your original method, then link {provider} in Account settings." |

## Settings sheet

One sheet, opened from the profile screen or drawer, with three tabs in this order: **App**, **Profile**, **Account**. An app may add its own tabs after these (for example Integrations in Cycle Travels).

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
| Photo | upload (square-cropped JPEG) or remove |
| Full name | optional, up to 100 characters |
| Username | required, 3 to 30 characters, `a-z 0-9 _ .`, unique; checked as you type (debounced 500 ms) |
| App-specific fields | for example bio and location in Cycle Travels |

Saved with one Save button through the app's own profile endpoint. `ProfileTab` in `lfd_account` lays it out: the app's `avatar` widget (photo and its buttons), username (with the app's `usernameError` from its availability check), full name, then `extraFields`; the app owns the controllers and the Save.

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
| Delete account | type `DELETE` | Deletes all app data, the profile, the photo and the Firebase user. Signs out everywhere. Cannot be undone. |

Paid subscriptions (Talivo) are shown above the Email section and are not part of this spec.

With `hideCredentialsUntilPassword` (Mesozoica), an account without a password sees no Email or Password section until it taps **Add** on the Password row (App Store guideline 4: an Apple-only account is not asked for an email).

### Re-authentication

Firebase requires a recent sign-in for email, password and link changes. `lfd_account` handles this: it uses the current password when the user typed one, otherwise it re-confirms with Google or Apple, and retries once. Cancelling the re-confirmation cancels the change.

## Session

The app session the backend hands out lasts 7 days. The app renews it from Firebase, so someone using the app stays signed in, a stolen session expires within a week, and an email change reaches the app. Either at every launch with `AccountController.refreshSession()` (Talivo, Cycle Travels), or by re-exchanging a fresh Firebase ID token when the API answers 401 and retrying once (Mesozoica, Encyclopia). If Firebase no longer knows the user or the backend refuses, the app signs out. Offline it keeps the current session.

## Backend

Every backend implements these. New apps use these exact paths. Existing apps may keep older paths as aliases while old app versions are still in use.

| Method and path | Auth | Does |
| --- | --- | --- |
| `POST /auth/firebase` `{id_token}` | none | Verifies the Firebase ID token. Finds the user by Firebase uid, creating it if new. Syncs email from the token. Returns the app session and user. |
| `DELETE /account/data` | session | Deletes the user's app data and keeps the account. 204. |
| `DELETE /account` | session | Deletes all app rows and files for the user, then the Firebase user through the Admin SDK. 204. |

Rules for `POST /auth/firebase`:

- The uid is the identity. Users are not matched by email, with one exception: a user created before the app moved to Firebase (no uid stored yet) is claimed by a new uid when the token's email is verified and equal to theirs. The uid is stored and the user signs in to their existing account.
- Any other new uid whose email already belongs to a user returns 409 `{"code": "email_in_use"}`.
- Email from the token overwrites the stored email when it is verified and no other user has it. This is how an email change reaches the app.

Not part of the contract, and in none of the apps any more: password hashes, `/auth/login`, `/auth/register`, `/auth/link/*`, `/auth/linked-accounts`, unlinked-provider lists.

## Status

| App | Sign-in | Account tab | Backend contract |
| --- | --- | --- | --- |
| Talivo | **On `lfd_account`.** Password, Google, Apple | Spec | Spec. The admin web has no login: the learnfromdata gateway signs its calls |
| Mesozoica | **On `lfd_account`.** Password, Google, Apple | Spec; Apple-only accounts see no email or password fields until they link a password (App Store guideline 4) | Spec |
| Encyclopia | **On `lfd_account`.** Password, Google, Apple (Google and Apple need enabling in Firebase) | Spec | Spec |
| Cycle Travels | **On `lfd_account`.** Password, Google, Apple (iOS) | Spec; tabs App, Profile, Account, Integrations | Spec. Existing passwords were imported into Firebase (uid = profile id); the hash column is gone |

Update this table as each app moves onto `lfd_account`.

## Adding a new app

1. Create a Firebase project; enable Email/Password, Google, and Apple if the app ships on iOS.
2. Add `lfd_account` (see [flutter/README.md](flutter/README.md)) and implement its `AccountBackend` (four short methods calling your API).
3. Implement the three backend endpoints above.
4. Build the settings sheet with the three tabs: the app's App tab, `ProfileTab` and `AccountTab`, given the `AccountController`.
