# lfd_account

Shared sign-in, session and account code for the Learn from Data apps. It implements the behaviour in [../SPEC.md](../SPEC.md): `AccountController` (Firebase), `AppSession` with `SessionStore` and `AccountApi` (the app's own session, on its `lfd_api` client), and the widgets `SignInView` and `AccountSettingsSheet` (with `ProfileTab` and `AccountTab`).

## Add it to an app

```yaml
dependencies:
  lfd_account:
    git:
      url: https://github.com/dezwier/learnfromdata.git
      path: shared/account/flutter
      ref: main   # or a commit, to pin
```

It needs `lfd_api` and `lfd_settings` from the same commit.

## Wire it up

The session, on the app's one `ApiClient` (lfd_api):

```dart
final store = SessionStore();                    // auth_token and current_user in shared preferences
late final AppSession session = AppSession(store: store, api: AccountApi(api));
final api = ApiClient(
  baseUrl: '${AppConfig.baseUrl}/api/v1',
  token: store.token,
  refresh: session.refresh,                      // optional: a fresh Firebase token on a 401
  onUnauthorized: session.unauthorized,          // calls session.onExpired, not right after a sign-out
);
```

The four backend calls, with the app's own user model:

```dart
class MyAccountBackend implements AccountBackend {
  @override
  Future<void> signedIn(String firebaseIdToken) async {
    final grant = await session.start(firebaseIdToken);   // stores the JWT and the user
    user = User.fromJson(grant.user);
  }

  @override
  Future<void> signedOut() => session.end();

  @override
  Future<void> deleteData() => session.api.deleteData();

  @override
  Future<void> deleteAccount() async {
    await session.api.deleteAccount();
    await session.endQuietly();   // in-flight 401s are not "session expired"
  }
}
```

Create one controller for the app, after `Firebase.initializeApp`:

```dart
final account = AccountController(
  backend: MyAccountBackend(),
  methods: {SignInMethod.password, SignInMethod.google, SignInMethod.apple},
  googleServerClientId: const String.fromEnvironment('GOOGLE_WEB_CLIENT_ID'),
);
```

Leave `SignInMethod.apple` out for apps that are not on iOS.

At every launch, once the controller exists, call `await account.refreshSession()` before the first API call. It trades a fresh Firebase token for a new app session (sessions last 7 days, SPEC.md Session) and returns whether the user is signed in. `signedIn` should throw `AccountException` when the backend refuses the token, so the app signs out; other errors count as offline.

## Use it from the UI

The sign-in screen and the settings sheet:

```dart
SignInView(
  account: account,
  strings: l10n.signInStrings,          // SignInStrings; English by default
  saveUsername: (name) => saveProfile(username: name),  // the Sign up tab's Username, saved once signed in
  header: const MyLogo(),               // optional
  onError: showErrorToast,
  onNotice: showToast,
);

AccountSettingsSheet(
  appTab: const MyAppTab(),
  profile: ProfileSettings(
    username: user.username,
    fullName: user.fullName,
    avatar: user.avatar,                // the stored avatar id; the tab has the picker
    avatarSeed: user.id,
    isUsernameAvailable: session.api.usernameAvailable,
    save: ({username, required fullName, avatar}) => saveProfile(username, fullName, avatar),
  ),
  accountTab: AccountTab(account: account, deleteDataBody: 'Your rides go.'),
);
```

The sign-in screen looks and works the same in every app; do not build your own. The controller's calls, for the Account tab and tests:

| Screen | Calls |
| --- | --- |
| Sign in | `signInWithEmail`, `createAccount`, `sendPasswordReset`, `signInWith(SignInMethod.google)` |
| Account tab, email | `email`, `changeEmail(newEmail, currentPassword: …)` |
| Account tab, password | `hasPassword` picks the form; `setPassword(currentPassword: …, newPassword: …)` changes or adds it |
| Account tab, sign-in methods | `methods`, `linked`, `canUnlink(m)`, `link(m)`, `unlink(m)`, `busy` for spinners |
| Account tab, danger zone | `deleteData()`, `deleteAccount()` |
| App tab | `signOut()` |

Every failure is an `AccountException` with an `error` code (to localize) and an English `message`; `accountErrorMessage(error)` gives one line for it, an `ApiException` or anything else. Google and Apple actions return `false` when the user closes the sheet; show nothing then.

`AccountController` is a `ChangeNotifier`: rebuild with `ListenableBuilder` or `Provider` to show linked methods and `busy` state.

## Platform setup

- **Google on Android and iOS:** pass the OAuth *web* client id as `googleServerClientId`. Android needs the app's SHA-1 in Firebase; iOS needs the reversed client id URL scheme in `Info.plist`.
- **Apple:** native sheet on iOS and macOS only (add the Sign in with Apple entitlement). `isAvailable(SignInMethod.apple)` is false on Android and web; hide the button there.
- **Google on web:** Firebase popup; add the site's domain under Firebase → Authentication → Settings → Authorized domains.

## Test

```bash
flutter test
```
