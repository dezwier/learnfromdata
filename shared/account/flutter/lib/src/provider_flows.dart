import 'dart:convert';
import 'dart:math';

import 'package:crypto/crypto.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:google_sign_in/google_sign_in.dart';
import 'package:sign_in_with_apple/sign_in_with_apple.dart';

import 'account_exception.dart';
import 'sign_in_method.dart';

/// Runs Google or Apple against Firebase. Every method returns `null` when the
/// user closes the sheet or popup.
abstract class ProviderFlows {
  Future<bool> isAvailable(SignInMethod method);
  Future<UserCredential?> signIn(FirebaseAuth auth, SignInMethod method);
  Future<UserCredential?> link(User user, SignInMethod method);
  Future<UserCredential?> reauthenticate(User user, SignInMethod method);

  /// Forget the cached Google account so the picker shows next time.
  Future<void> signOut();
}

/// Native Google and Apple sheets on mobile, Firebase popups on web.
///
/// Android and iOS need the Google *web* client id as [googleServerClientId]
/// so Google returns an ID token Firebase accepts. Apple uses the native sheet
/// on iOS and macOS, and Firebase's web flow elsewhere.
class FirebaseProviderFlows implements ProviderFlows {
  FirebaseProviderFlows({String? googleServerClientId})
      : _google = GoogleSignIn(
          scopes: const ['email'],
          serverClientId: kIsWeb || (googleServerClientId ?? '').isEmpty
              ? null
              : googleServerClientId,
        );

  final GoogleSignIn _google;

  static bool get _nativeApple =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.iOS ||
          defaultTargetPlatform == TargetPlatform.macOS);

  @override
  Future<bool> isAvailable(SignInMethod method) async {
    switch (method) {
      case SignInMethod.password:
      case SignInMethod.google:
        return true;
      case SignInMethod.apple:
        return kIsWeb || !_nativeApple || await SignInWithApple.isAvailable();
    }
  }

  @override
  Future<UserCredential?> signIn(FirebaseAuth auth, SignInMethod method) => _run(
        method,
        popup: (provider) => auth.signInWithPopup(provider),
        native: (credential) => auth.signInWithCredential(credential),
        webFlow: (provider) => auth.signInWithProvider(provider),
      );

  @override
  Future<UserCredential?> link(User user, SignInMethod method) => _run(
        method,
        popup: (provider) => user.linkWithPopup(provider),
        native: (credential) => user.linkWithCredential(credential),
        webFlow: (provider) => user.linkWithProvider(provider),
      );

  @override
  Future<UserCredential?> reauthenticate(User user, SignInMethod method) => _run(
        method,
        popup: (provider) => user.reauthenticateWithPopup(provider),
        native: (credential) => user.reauthenticateWithCredential(credential),
        webFlow: (provider) => user.reauthenticateWithProvider(provider),
      );

  @override
  Future<void> signOut() async {
    if (kIsWeb) return;
    try {
      await _google.signOut();
    } catch (_) {
      // Nothing cached.
    }
  }

  Future<UserCredential?> _run(
    SignInMethod method, {
    required Future<UserCredential> Function(AuthProvider) popup,
    required Future<UserCredential> Function(AuthCredential) native,
    required Future<UserCredential> Function(AuthProvider) webFlow,
  }) async {
    try {
      if (method == SignInMethod.password) {
        throw ArgumentError('Password is not a provider flow');
      }
      final provider = method == SignInMethod.google
          ? (GoogleAuthProvider()..addScope('email'))
          : (AppleAuthProvider()..addScope('email')..addScope('name'));
      if (kIsWeb) return await popup(provider);
      if (method == SignInMethod.apple && !_nativeApple) return await webFlow(provider);

      final credential = method == SignInMethod.google
          ? await _googleCredential()
          : await _appleCredential();
      if (credential == null) return null;
      return await native(credential);
    } on FirebaseAuthException catch (e) {
      if (AccountException.isCancellation(e)) return null;
      rethrow;
    }
  }

  Future<AuthCredential?> _googleCredential() async {
    try {
      // Always show the account picker, so linking can pick a different account.
      await signOut();
      final account = await _google.signIn();
      if (account == null) return null;
      final auth = await account.authentication;
      if ((auth.idToken ?? '').isEmpty) return null;
      return GoogleAuthProvider.credential(idToken: auth.idToken, accessToken: auth.accessToken);
    } on PlatformException catch (e) {
      if (isGoogleCancellation(e)) return null;
      rethrow;
    }
  }

  /// Android reports a closed picker in several ways (code 12501, or a
  /// generic sign_in_failed); iOS uses sign_in_canceled.
  @visibleForTesting
  static bool isGoogleCancellation(PlatformException e) {
    final code = e.code.toLowerCase();
    final message = (e.message ?? '').toLowerCase();
    return code == GoogleSignIn.kSignInCanceledError ||
        code.contains('cancel') ||
        message.contains('cancel') ||
        code.contains('12501') ||
        message.contains('12501') ||
        (code == 'sign_in_failed' && message.contains('signin failed'));
  }

  Future<AuthCredential?> _appleCredential() async {
    final rawNonce = _nonce();
    try {
      final apple = await SignInWithApple.getAppleIDCredential(
        scopes: const [AppleIDAuthorizationScopes.email, AppleIDAuthorizationScopes.fullName],
        nonce: sha256.convert(utf8.encode(rawNonce)).toString(),
      );
      if ((apple.identityToken ?? '').isEmpty) return null;
      return OAuthProvider('apple.com').credential(
        idToken: apple.identityToken,
        rawNonce: rawNonce,
        accessToken: apple.authorizationCode,
      );
    } on SignInWithAppleAuthorizationException catch (e) {
      if (e.code == AuthorizationErrorCode.canceled) return null;
      rethrow;
    }
  }

  static String _nonce([int length = 32]) {
    const chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVXYZabcdefghijklmnopqrstuvwxyz-._';
    final random = Random.secure();
    return List.generate(length, (_) => chars[random.nextInt(chars.length)]).join();
  }
}
