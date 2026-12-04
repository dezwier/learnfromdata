import 'dart:convert';
import 'dart:math';

import 'package:crypto/crypto.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/foundation.dart';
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

/// Google: native sheet on Android and iOS, Firebase popup on web. Android
/// needs the Google *web* client id as [googleServerClientId].
///
/// Apple: native sheet on iOS and macOS only. Web and Android would need an
/// Apple Services ID set up in Apple and Firebase, so Apple is unavailable there.
class FirebaseProviderFlows implements ProviderFlows {
  FirebaseProviderFlows({String? googleServerClientId})
      : _googleServerClientId =
            (googleServerClientId ?? '').isEmpty ? null : googleServerClientId;

  final String? _googleServerClientId;
  Future<void>? _googleReady;

  /// google_sign_in 7 must be initialized once before any other call.
  Future<GoogleSignIn> _google() async {
    _googleReady ??= GoogleSignIn.instance.initialize(serverClientId: _googleServerClientId);
    await _googleReady;
    return GoogleSignIn.instance;
  }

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
        return _nativeApple && await SignInWithApple.isAvailable();
    }
  }

  @override
  Future<UserCredential?> signIn(FirebaseAuth auth, SignInMethod method) => _run(
        method,
        popup: (provider) => auth.signInWithPopup(provider),
        native: (credential) => auth.signInWithCredential(credential),
      );

  @override
  Future<UserCredential?> link(User user, SignInMethod method) => _run(
        method,
        popup: (provider) => user.linkWithPopup(provider),
        native: (credential) => user.linkWithCredential(credential),
      );

  @override
  Future<UserCredential?> reauthenticate(User user, SignInMethod method) => _run(
        method,
        popup: (provider) => user.reauthenticateWithPopup(provider),
        native: (credential) => user.reauthenticateWithCredential(credential),
      );

  @override
  Future<void> signOut() async {
    if (kIsWeb || _googleReady == null) return;
    try {
      await (await _google()).signOut();
    } catch (_) {
      // Nothing cached.
    }
  }

  Future<UserCredential?> _run(
    SignInMethod method, {
    required Future<UserCredential> Function(AuthProvider) popup,
    required Future<UserCredential> Function(AuthCredential) native,
  }) async {
    try {
      if (method == SignInMethod.password) {
        throw ArgumentError('Password is not a provider flow');
      }
      if (method == SignInMethod.apple && !_nativeApple) {
        throw UnsupportedError('Sign in with Apple needs iOS or macOS');
      }
      if (kIsWeb) return await popup(GoogleAuthProvider()..addScope('email'));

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
      final google = await _google();
      // Always show the account picker, so linking can pick a different account.
      await signOut();
      final account = await google.authenticate(scopeHint: const ['email']);
      final idToken = account.authentication.idToken;
      if (idToken == null || idToken.isEmpty) return null;
      return GoogleAuthProvider.credential(idToken: idToken);
    } on GoogleSignInException catch (e) {
      if (isGoogleCancellation(e)) return null;
      rethrow;
    }
  }

  @visibleForTesting
  static bool isGoogleCancellation(GoogleSignInException e) =>
      e.code == GoogleSignInExceptionCode.canceled;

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
