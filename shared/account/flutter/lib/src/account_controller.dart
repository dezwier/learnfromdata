import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/foundation.dart';

import 'account_backend.dart';
import 'account_exception.dart';
import 'provider_flows.dart';
import 'sign_in_method.dart';

/// Sign-in and account actions from SPEC.md, for one app.
///
/// Credentials go straight to Firebase; [backend] only exchanges the session
/// and deletes data. Every failure is an [AccountException]. Google and Apple
/// actions return `false` when the user closes the sheet.
class AccountController extends ChangeNotifier {
  AccountController({
    required AccountBackend backend,
    required Set<SignInMethod> methods,
    FirebaseAuth? auth,
    ProviderFlows? flows,
    String? googleServerClientId,
  })  : _backend = backend,
        _auth = auth ?? FirebaseAuth.instance,
        _flows = flows ?? FirebaseProviderFlows(googleServerClientId: googleServerClientId),
        methods = Set.unmodifiable(methods) {
    _userChanges = _auth.userChanges().listen((_) => notifyListeners());
  }

  final AccountBackend _backend;
  final FirebaseAuth _auth;
  final ProviderFlows _flows;
  late final StreamSubscription<User?> _userChanges;

  /// The methods this app offers (Apple only for apps on iOS).
  final Set<SignInMethod> methods;

  SignInMethod? _busy;

  /// The method whose action is running, for a spinner on its button.
  SignInMethod? get busy => _busy;

  User? get user => _auth.currentUser;
  String? get email => user?.email;

  /// Methods linked to the signed-in Firebase user.
  Set<SignInMethod> get linked => {
        for (final info in user?.providerData ?? const <UserInfo>[])
          if (SignInMethod.fromProviderId(info.providerId) case final method?) method,
      };

  bool get hasPassword => linked.contains(SignInMethod.password);

  bool canUnlink(SignInMethod method) => linked.contains(method) && linked.length > 1;

  /// Whether [method] can run on this device (Apple needs iOS 13+ natively).
  Future<bool> isAvailable(SignInMethod method) async =>
      methods.contains(method) && await _flows.isAvailable(method);

  // Sign-in screen.

  Future<void> signInWithEmail(String email, String password) => _guard(
        SignInMethod.password,
        () async {
          final result = await _auth.signInWithEmailAndPassword(email: email.trim(), password: password);
          await _startSession(result.user);
        },
      );

  /// Creates the account; true when it is new. An email that already has an
  /// account with this password signs in to it instead (false), so the Sign up
  /// tab works for someone who already signed up. Any other password for that
  /// email is [AccountError.emailInUse].
  Future<bool> createAccount(String email, String password, {String? displayName}) => _guard(
        SignInMethod.password,
        () async {
          _checkPassword(password);
          final address = email.trim();
          final UserCredential result;
          try {
            result = await _auth.createUserWithEmailAndPassword(email: address, password: password);
          } on FirebaseAuthException catch (e) {
            if (e.code != 'email-already-in-use') rethrow;
            await _signInExisting(address, password);
            return false;
          }
          final name = displayName?.trim() ?? '';
          if (name.isNotEmpty) await result.user?.updateDisplayName(name);
          await _startSession(result.user);
          return true;
        },
      );

  Future<void> _signInExisting(String email, String password) async {
    final UserCredential existing;
    try {
      existing = await _auth.signInWithEmailAndPassword(email: email, password: password);
    } on FirebaseAuthException catch (e) {
      if (AccountException.fromFirebase(e).error != AccountError.wrongPassword) rethrow;
      throw const AccountException(
        AccountError.emailInUse,
        'This email already has an account, with another password or with Google or Apple. '
        'Sign in instead.',
      );
    }
    await _startSession(existing.user);
  }

  /// Sends a reset link. Does not reveal whether the email is registered.
  Future<void> sendPasswordReset(String email) => _guard(SignInMethod.password, () async {
        try {
          await _auth.sendPasswordResetEmail(email: email.trim());
        } on FirebaseAuthException catch (e) {
          if (e.code != 'user-not-found') rethrow;
        }
      });

  /// Google or Apple: signs in, or creates the account on first use.
  Future<bool> signInWith(SignInMethod method) => _guard(method, () async {
        final result = await _flows.signIn(_auth, method);
        if (result == null) return false;
        await _startSession(result.user);
        return true;
      });

  /// At app launch: trade a fresh Firebase ID token for a new app session, so
  /// app sessions can be short-lived and email changes reach the app.
  ///
  /// Returns whether the user is signed in afterwards. Without a Firebase user
  /// any app session is dropped. When Firebase or the backend refuses (user
  /// deleted or disabled, [AccountException] from [AccountBackend.signedIn]),
  /// it signs out. Offline, any other Firebase failure, a server error or no
  /// answer within [timeout] keeps the current session, so a slow or broken
  /// network never blocks launch or signs anyone out.
  Future<bool> refreshSession({Duration timeout = const Duration(seconds: 8)}) =>
      _refreshSession().timeout(timeout, onTimeout: () => true);

  Future<bool> _refreshSession() async {
    final user = _auth.currentUser;
    if (user == null) {
      await _backend.signedOut();
      return false;
    }
    final String? token;
    try {
      token = await user.getIdToken(true);
    } on FirebaseAuthException catch (e) {
      if (!firebaseUserIsGone(e.code)) return true;
      await signOut();
      return false;
    }
    if (token == null || token.isEmpty) return true;
    try {
      await _backend.signedIn(token);
      return true;
    } on AccountException {
      await signOut();
      return false;
    } catch (_) {
      return true;
    }
  }

  Future<void> signOut() async {
    await _flows.signOut();
    await _auth.signOut();
    await _backend.signedOut();
  }

  // Account tab.

  /// Links Google or Apple. Passwords are added with [setPassword].
  Future<bool> link(SignInMethod method) => _guard(method, () async {
        if (method == SignInMethod.password) {
          throw ArgumentError('Add a password with setPassword');
        }
        final result = await _flows.link(_requireUser(), method);
        if (result == null) return false;
        await _reload();
        return true;
      });

  Future<void> unlink(SignInMethod method) => _guard(method, () async {
        if (!canUnlink(method)) {
          throw const AccountException(
            AccountError.lastMethod,
            'Link another method before removing this one.',
          );
        }
        await _requireUser().unlink(method.providerId);
        if (method == SignInMethod.google) await _flows.signOut();
        await _reload();
      });

  /// Changes the password, or adds one to a Google- or Apple-only account.
  ///
  /// Returns `false` if the user cancelled the Google or Apple re-confirmation.
  Future<bool> setPassword({String? currentPassword, required String newPassword}) =>
      _guard(SignInMethod.password, () async {
        _checkPassword(newPassword);
        final user = _requireUser();
        if (hasPassword) {
          await _confirmPassword(user, currentPassword);
          await user.updatePassword(newPassword);
          return true;
        }
        final email = user.email;
        if (email == null || email.isEmpty) {
          throw const AccountException(AccountError.invalidEmail, 'Add an email address first.');
        }
        final done = await _withRecentLogin(
          () => user.linkWithCredential(EmailAuthProvider.credential(email: email, password: newPassword)),
        );
        if (done) await _reload();
        return done;
      });

  /// Sends a confirmation link to [newEmail]; the email changes once it is opened.
  ///
  /// Accounts with a password must pass [currentPassword]. Returns `false` if
  /// the user cancelled the Google or Apple re-confirmation.
  Future<bool> changeEmail(String newEmail, {String? currentPassword}) =>
      _guard(SignInMethod.password, () async {
        final user = _requireUser();
        final target = newEmail.trim();
        if (hasPassword) {
          await _confirmPassword(user, currentPassword);
          await user.verifyBeforeUpdateEmail(target);
          return true;
        }
        return _withRecentLogin(() => user.verifyBeforeUpdateEmail(target));
      });

  Future<void> deleteData() => _guard(null, _backend.deleteData);

  /// Deletes everything server-side (including the Firebase user), then signs out.
  Future<void> deleteAccount() => _guard(null, () async {
        await _backend.deleteAccount();
        await signOut();
      });

  // Internals.

  Future<void> _startSession(User? user) async {
    final token = await user?.getIdToken();
    if (token == null || token.isEmpty) {
      throw const AccountException(AccountError.unknown, 'Could not get a sign-in token.');
    }
    try {
      await _backend.signedIn(token);
    } catch (_) {
      // Never leave Firebase signed in without an app session.
      await _auth.signOut();
      rethrow;
    }
  }

  Future<void> _confirmPassword(User user, String? currentPassword) async {
    if (currentPassword == null || currentPassword.isEmpty) {
      throw const AccountException(AccountError.needsPassword, 'Enter your current password.');
    }
    try {
      await user.reauthenticateWithCredential(
        EmailAuthProvider.credential(email: user.email ?? '', password: currentPassword),
      );
    } on FirebaseAuthException catch (e) {
      final mapped = AccountException.fromFirebase(e);
      if (mapped.error == AccountError.wrongPassword) {
        throw const AccountException(AccountError.wrongPassword, 'Your current password is wrong.');
      }
      throw mapped;
    }
  }

  /// Runs [action]; if Firebase wants a recent sign-in, re-confirms with
  /// Google or Apple and retries once. `false` when that was cancelled.
  Future<bool> _withRecentLogin(Future<Object?> Function() action) async {
    try {
      await action();
      return true;
    } on FirebaseAuthException catch (e) {
      if (e.code != 'requires-recent-login') rethrow;
    }
    final provider = linked.where((m) => m != SignInMethod.password).firstOrNull;
    if (provider == null) {
      throw const AccountException(AccountError.needsPassword, 'Enter your current password.');
    }
    final again = await _flows.reauthenticate(_requireUser(), provider);
    if (again == null) return false;
    await action();
    return true;
  }

  User _requireUser() {
    final user = _auth.currentUser;
    if (user == null) {
      throw const AccountException(AccountError.requiresRecentLogin, 'You are signed out. Sign in again.');
    }
    return user;
  }

  Future<void> _reload() async {
    await user?.reload();
    notifyListeners();
  }

  static void _checkPassword(String password) {
    if (password.length < AccountException.minPasswordLength) {
      throw const AccountException(
        AccountError.weakPassword,
        'Use at least ${AccountException.minPasswordLength} characters.',
      );
    }
  }

  Future<T> _guard<T>(SignInMethod? method, Future<T> Function() action) async {
    _busy = method;
    notifyListeners();
    try {
      return await action();
    } on FirebaseAuthException catch (e) {
      throw AccountException.fromFirebase(e);
    } finally {
      _busy = null;
      notifyListeners();
    }
  }

  @override
  void dispose() {
    _userChanges.cancel();
    super.dispose();
  }
}
