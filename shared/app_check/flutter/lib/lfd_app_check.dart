/// Firebase App Check for the Learn from Data apps: proves to the API that a request comes
/// from the genuine app on a real device (App Attest on iPhone, Play Integrity on Android).
/// See ../SPEC.md.
library;

import 'dart:async';

import 'package:firebase_app_check/firebase_app_check.dart';
import 'package:flutter/foundation.dart';

/// The header that carries the token; `lfd-app-check` reads it on the API.
const appCheckHeader = 'X-Firebase-AppCheck';

/// Starts App Check and keeps the latest token, so [appCheckHeaders] can add it to every
/// request without waiting.
///
/// Call once, right after `Firebase.initializeApp`. Never throws and never waits on the
/// network: the first token arrives in the background, usually within a second.
class LfdAppCheck {
  LfdAppCheck._();

  static String? _token;
  static StreamSubscription<String?>? _changes;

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
      // The enum arguments: firebase_app_check 0.3 (firebase_core 3) has only these, and 0.4
      // still honours them.
      await FirebaseAppCheck.instance.activate(
        // ignore: deprecated_member_use
        appleProvider: debug
            ? AppleProvider.debug
            : appAttest
                ? AppleProvider.appAttestWithDeviceCheckFallback
                : AppleProvider.deviceCheck,
        // ignore: deprecated_member_use
        androidProvider: debug ? AndroidProvider.debug : AndroidProvider.playIntegrity,
      );
      await FirebaseAppCheck.instance.setTokenAutoRefreshEnabled(true);
      _changes ??= FirebaseAppCheck.instance.onTokenChange.listen((token) => _token = token);
      unawaited(refresh());
    } catch (error) {
      debugPrint('App Check could not start: $error');
    }
  }

  /// Asks for a token now (the SDK returns its cached one while it is valid).
  static Future<String?> refresh() async {
    try {
      _token = await FirebaseAppCheck.instance.getToken() ?? _token;
    } catch (error) {
      debugPrint('App Check token unavailable: $error');
    }
    return _token;
  }

  /// For tests.
  @visibleForTesting
  static set token(String? value) => _token = value;
}

/// The App Check header for a request, empty until there is a token. Pass it to the API
/// client's extra headers, e.g. `ApiClient(headers: appCheckHeaders, …)`.
Map<String, String> appCheckHeaders() {
  final token = LfdAppCheck.token;
  return token == null || token.isEmpty ? const {} : {appCheckHeader: token};
}
