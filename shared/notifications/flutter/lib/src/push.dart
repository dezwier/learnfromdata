import 'dart:async';
import 'dart:io' show Platform;

import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart' show kIsWeb, visibleForTesting;
import 'package:flutter/widgets.dart';
import 'package:permission_handler/permission_handler.dart';

/// A message's `data`: string keys and values, as the backend sent them.
typedef PushData = Map<String, dynamic>;

/// Posts this device's token to the app's backend (`POST /api/v1/auth/device-token`).
typedef RegisterToken = Future<void> Function(String token, String platform);

/// Runs when the app is in the background or terminated. Firebase reads the
/// native config (google-services.json, GoogleService-Info.plist) here.
@pragma('vm:entry-point')
Future<void> lfdPushBackgroundHandler(RemoteMessage message) async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    if (Firebase.apps.isEmpty) await Firebase.initializeApp();
  } catch (_) {
    // A misconfigured Firebase must not crash the background isolate.
  }
}

/// Push on Android and iOS. On web every call is a no-op and the streams are empty.
///
/// 1. `main()`: `await LfdPush.setUp()` after `Firebase.initializeApp`.
/// 2. Signed in: `LfdPush.register(post)`; it also re-sends the token when FCM rotates it.
/// 3. `LfdPush.onForeground` and `LfdPush.onOpen()` give the data of each message;
///    the app decides what to refresh or open.
class LfdPush {
  LfdPush._();

  static bool get _supported => !kIsWeb && (Platform.isAndroid || Platform.isIOS);

  static bool _setUp = false;
  static RegisterToken? _register;
  static StreamSubscription<String>? _refreshSub;
  static final Map<String, Future<void>> _inFlight = {};

  /// Background handler, the Android 13+ notification permission, and no
  /// system banner while the app is open on iOS (the app shows its own UI).
  static Future<void> setUp() async {
    if (_setUp || !_supported) return;
    _setUp = true;
    try {
      FirebaseMessaging.onBackgroundMessage(lfdPushBackgroundHandler);
      if (Platform.isAndroid) {
        await Permission.notification.request();
      } else {
        await FirebaseMessaging.instance.setForegroundNotificationPresentationOptions(
          alert: false,
          badge: false,
          sound: false,
        );
      }
    } catch (_) {
      // Firebase not configured: push stays off.
    }
  }

  /// Sends the current token to the backend, now and whenever it changes.
  /// Call it after sign-in and at launch when a session exists. Failures are silent.
  static Future<void> register(RegisterToken post) async {
    if (!_supported) return;
    _register = post;
    try {
      final messaging = FirebaseMessaging.instance;
      if (Platform.isIOS) {
        await messaging.requestPermission(alert: true, badge: true, sound: true);
      }
      _refreshSub ??= messaging.onTokenRefresh.listen(_post);
      final token = await messaging.getToken();
      if (token != null && token.isNotEmpty) await _post(token);
    } catch (_) {
      // FCM unavailable (no Google Play services, no APNs key, offline).
    }
  }

  /// Stop re-sending rotated tokens (after sign-out).
  static Future<void> unregister() async {
    _register = null;
    await _refreshSub?.cancel();
    _refreshSub = null;
  }

  static Future<void> _post(String token) {
    final post = _register;
    if (post == null) return Future.value();
    return _inFlight[token] ??= () async {
      try {
        await post(token, platform);
      } catch (_) {
        // Backend unreachable or session expired: the next launch retries.
      } finally {
        _inFlight.remove(token);
      }
    }();
  }

  /// `android`, `ios` or `web`, as the backend stores it.
  static String get platform {
    if (kIsWeb) return 'web';
    return Platform.isIOS ? 'ios' : 'android';
  }

  /// Data of messages that arrive while the app is open.
  static Stream<PushData> get onForeground {
    if (!_supported) return const Stream.empty();
    return FirebaseMessaging.onMessage.map((m) => m.data);
  }

  /// Data of notifications the user tapped: the one that launched the app (if
  /// any) first, then every later tap.
  static Stream<PushData> onOpen() {
    if (!_supported) return const Stream.empty();
    return openStream(
      initial: FirebaseMessaging.instance.getInitialMessage().then((m) => m?.data),
      later: FirebaseMessaging.onMessageOpenedApp.map((m) => m.data),
    );
  }

  @visibleForTesting
  static Stream<PushData> openStream({
    required Future<PushData?> initial,
    required Stream<PushData> later,
  }) async* {
    try {
      final first = await initial;
      if (first != null) yield first;
    } catch (_) {}
    yield* later;
  }

  @visibleForTesting
  static Future<void> debugPost(RegisterToken post, String token) {
    _register = post;
    return _post(token);
  }
}
