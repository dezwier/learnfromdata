/// The four calls an app's API makes for the account (SPEC.md, Backend).
///
/// Each app implements this with its own HTTP client and token storage.
abstract class AccountBackend {
  /// Exchange a Firebase ID token for an app session and store it
  /// (`POST /auth/firebase`). Creates the app user on first sign-in.
  Future<void> signedIn(String firebaseIdToken);

  /// Forget the app session (local only).
  Future<void> signedOut();

  /// Delete the user's app data, keep the account (`DELETE /account/data`).
  Future<void> deleteData();

  /// Delete app rows, files and the Firebase user (`DELETE /account`).
  Future<void> deleteAccount();
}
