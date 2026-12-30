/// Firebase App Check for the Learn from Data apps: proves to the API that a request comes
/// from the genuine app on a real device (App Attest on iPhone, Play Integrity on Android).
/// See ../SPEC.md.
library;

import 'dart:async';

import 'package:firebase_app_check/firebase_app_check.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';

/// The header that carries the token; `lfd-app-check` reads it on the API.
const appCheckHeader = 'X-Firebase-AppCheck';

/// Starts App Check and keeps the latest token, so [appCheckHeaders] can add it to every
/// request without waiting.
///
/// A token lives for about an hour and the SDK replaces it in time, but not while the app is in
/// the background. So the app asks again when it comes back to the foreground, and [renew]
/// gets a new one for a request the API refused (lfd_api `ApiClient(renewAppCheck:)`).
///
/// Call once, right after `Firebase.initializeApp`. Never throws and never waits on the
/// network: the first token arrives in the background, usually within a second.
class LfdAppCheck {
  LfdAppCheck._();

  static String? _token;
  static StreamSubscription<String?>? _changes;
  static AppLifecycleListener? _resumes;
  static Future<bool>? _renewing;
  static DateTime? _renewedAt;
  static bool _renewed = false;

  /// A request refused within this long of a renewal gets that renewal's answer: requests that
  /// went out together with the old token share one new one, and a device that can't attest
  /// isn't asked again for each of them.
  static const renewEvery = Duration(seconds: 30);

  /// Replaces the SDK in tests: the token, forced (a new one) or not.
  @visibleForTesting
  static Future<String?> Function(bool force)? fetchToken;

  /// The latest token, or null before the first one (or when the device can't attest).
  static String? get token => _token;

  /// [debug]: use the debug providers (simulators, emulators, debug builds). Their token
  /// is printed in the log on first run; add it in the Firebase console (App Check, Apps,
  /// Manage debug tokens) to have the API accept it. Web is not activated: it would need a
  /// reCAPTCHA key, and its requests then go without a token.
  ///
  /// [appAttest]: on iPhone, App Attest (stronger) instead of DeviceCheck. It needs the App
  /// Attest capability on the bundle id, the `com.apple.developer.devicecheck.appattest-environment`
  /// entitlement and new provisioning profiles; DeviceCheck needs none of that.
  static Future<void> activate({bool debug = kDebugMode, bool appAttest = false}) async {
    if (kIsWeb) return;
    try {
      await FirebaseAppCheck.instance.activate(
        providerApple: debug
            ? const AppleDebugProvider()
            : appAttest
                ? const AppleAppAttestWithDeviceCheckFallbackProvider()
                : const AppleDeviceCheckProvider(),
        providerAndroid: debug ? const AndroidDebugProvider() : const AndroidPlayIntegrityProvider(),
      );
      await FirebaseAppCheck.instance.setTokenAutoRefreshEnabled(true);
      _changes ??= FirebaseAppCheck.instance.onTokenChange.listen((token) => _token = token);
      watchResume();
      unawaited(refresh());
    } catch (error) {
      debugPrint('App Check could not start: $error');
    }
  }

  /// Asks for a token now (the SDK returns its cached one while it is valid).
  static Future<String?> refresh() async {
    try {
      _token = await _fetch(false) ?? _token;
    } catch (error) {
      debugPrint('App Check token unavailable: $error');
    }
    return _token;
  }

  /// A new token, for a request the API refused with `app_check_failed`: true when there is
  /// another one than before, so the request is worth sending again. Never throws.
  static Future<bool> renew() {
    final at = _renewedAt;
    if (at != null && DateTime.now().difference(at) < renewEvery) return Future.value(_renewed);
    return _renewing ??= _renew().whenComplete(() => _renewing = null);
  }

  static Future<bool> _renew() async {
    final before = _token;
    String? fresh;
    try {
      fresh = await _fetch(true);
    } catch (error) {
      debugPrint('App Check token could not be renewed: $error');
    }
    _renewed = fresh != null && fresh.isNotEmpty && fresh != before;
    if (_renewed) _token = fresh;
    _renewedAt = DateTime.now();
    return _renewed;
  }

  /// Asks for a token each time the app comes back to the foreground: the SDK renews nothing
  /// while the app is in the background, so the one kept here may have expired meanwhile.
  /// [activate] calls it.
  @visibleForTesting
  static void watchResume() {
    _resumes ??= AppLifecycleListener(onResume: () => unawaited(refresh()));
  }

  static Future<String?> _fetch(bool force) =>
      (fetchToken ?? (bool force) => FirebaseAppCheck.instance.getToken(force))(force);

  /// For tests.
  @visibleForTesting
  static set token(String? value) => _token = value;

  /// For tests: as before [activate].
  @visibleForTesting
  static void reset() {
    _token = null;
    fetchToken = null;
    _renewing = null;
    _renewedAt = null;
    _renewed = false;
    _resumes?.dispose();
    _resumes = null;
  }
}

/// The App Check header for a request, empty until there is a token. Pass it to the API
/// client's extra headers, e.g. `ApiClient(headers: appCheckHeaders, …)`.
Map<String, String> appCheckHeaders() {
  final token = LfdAppCheck.token;
  return token == null || token.isEmpty ? const {} : {appCheckHeader: token};
}
