# lfd_account

Shared sign-in and account logic for the Learn from Data apps. It implements the behaviour in [../SPEC.md](../SPEC.md). It has no widgets: each app keeps its own screens and binds them to one `AccountController`.

## Add it to an app

```yaml
dependencies:
  lfd_account:
    git:
      url: https://github.com/dezwier/learnfromdata.git
      path: shared/account/flutter
      ref: main   # or a commit, to pin
```

Run `flutter pub upgrade lfd_account` to pick up changes.

## Wire it up

Implement the four backend calls with the app's own API client:

```dart
class MyAccountBackend implements AccountBackend {
  @override
  Future<void> signedIn(String firebaseIdToken) async {
    final body = await api.post('/auth/firebase', {'id_token': firebaseIdToken});
    await tokenStorage.save(body['access_token']);
  }

  @override
  Future<void> signedOut() => tokenStorage.clear();

  @override
  Future<void> deleteData() => api.delete('/account/data');

  @override
  Future<void> deleteAccount() => api.delete('/account');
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

| Screen | Calls |
| --- | --- |
| Sign in | `signInWithEmail`, `createAccount`, `sendPasswordReset`, `signInWith(SignInMethod.google)` |
| Account tab, email | `email`, `changeEmail(newEmail, currentPassword: …)` |
| Account tab, password | `hasPassword` picks the form; `setPassword(currentPassword: …, newPassword: …)` changes or adds it |
| Account tab, sign-in methods | `methods`, `linked`, `canUnlink(m)`, `link(m)`, `unlink(m)`, `busy` for spinners |
| Account tab, danger zone | `deleteData()`, `deleteAccount()` |
| App tab | `signOut()` |

Every failure is an `AccountException` with an `error` code (to localize) and an English `message`. Google and Apple actions return `false` when the user closes the sheet; show nothing then.

`AccountController` is a `ChangeNotifier`: rebuild with `ListenableBuilder` or `Provider` to show linked methods and `busy` state.

## Platform setup

- **Google on Android and iOS:** pass the OAuth *web* client id as `googleServerClientId`. Android needs the app's SHA-1 in Firebase; iOS needs the reversed client id URL scheme in `Info.plist`.
- **Apple:** native sheet on iOS and macOS only (add the Sign in with Apple entitlement). `isAvailable(SignInMethod.apple)` is false on Android and web; hide the button there.
- **Google on web:** Firebase popup; add the site's domain under Firebase → Authentication → Settings → Authorized domains.

## Test

```bash
flutter test
```
