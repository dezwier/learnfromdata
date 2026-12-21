import 'package:firebase_auth/firebase_auth.dart';

/// What went wrong, for apps that show their own (localized) message.
enum AccountError {
  wrongPassword,
  weakPassword,
  invalidEmail,
  emailInUse,
  credentialInUse,
  lastMethod,
  needsPassword,
  requiresRecentLogin,
  network,
  tooManyRequests,
  userDisabled,
  unknown,
}

/// True when Firebase says the signed-in user is no more (deleted, disabled, or its
/// sign-in revoked). Any other failure to get a token (no network, a server error, too many
/// requests) says nothing about the user, and must not sign anyone out.
bool firebaseUserIsGone(String code) =>
    const {'user-not-found', 'user-disabled', 'user-token-expired', 'invalid-user-token'}.contains(code);

/// The only error type `AccountController` throws. [message] is plain English.
///
/// A cancelled Google or Apple sheet is not an error: those methods return
/// `false` instead.
class AccountException implements Exception {
  const AccountException(this.error, this.message);

  final AccountError error;
  final String message;

  static const minPasswordLength = 8;

  static AccountException fromFirebase(FirebaseAuthException e) {
    switch (e.code) {
      case 'wrong-password':
      case 'invalid-credential':
      case 'invalid-login-credentials':
      case 'user-not-found':
        return const AccountException(
          AccountError.wrongPassword,
          'The email or password is wrong.',
        );
      case 'weak-password':
      case 'password-does-not-meet-requirements':
        return const AccountException(
          AccountError.weakPassword,
          'Use at least $minPasswordLength characters.',
        );
      case 'invalid-email':
        return const AccountException(AccountError.invalidEmail, 'That email address is not valid.');
      case 'email-already-in-use':
        return const AccountException(
          AccountError.emailInUse,
          'This email already has an account. Sign in instead.',
        );
      case 'account-exists-with-different-credential':
        return const AccountException(
          AccountError.emailInUse,
          'This email already has an account. Sign in with your original method, '
          'then link this one in Account settings.',
        );
      case 'credential-already-in-use':
        return const AccountException(
          AccountError.credentialInUse,
          'This account is already used by another account.',
        );
      case 'requires-recent-login':
        return const AccountException(
          AccountError.requiresRecentLogin,
          'Please confirm it is you and try again.',
        );
      case 'network-request-failed':
        return const AccountException(AccountError.network, 'No connection. Try again.');
      case 'too-many-requests':
        return const AccountException(
          AccountError.tooManyRequests,
          'Too many attempts. Wait a moment and try again.',
        );
      case 'user-disabled':
        return const AccountException(AccountError.userDisabled, 'This account is disabled.');
      default:
        return AccountException(AccountError.unknown, e.message ?? e.code);
    }
  }

  /// Popup and native-sheet codes that mean the user closed the dialog.
  static bool isCancellation(FirebaseAuthException e) => const {
        'popup-closed-by-user',
        'cancelled-popup-request',
        'web-context-canceled',
        'web-context-cancelled',
        'canceled',
        'cancelled',
      }.contains(e.code);

  @override
  String toString() => message;
}
