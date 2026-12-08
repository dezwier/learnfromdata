import 'dart:async';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:package_info_plus/package_info_plus.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// Sends one batch to the app's API: `POST /analytics/events` with [body] (lfd-analytics).
typedef SendEvents = Future<void> Function(Map<String, dynamic> body);

/// The app's analytics: a few named events, sent in small batches through the app's own API
/// (../../SPEC.md).
///
/// ```dart
/// final analytics = LfdAnalytics(send: (body) => api.post('/analytics/events', body: body));
/// await analytics.start();               // install id, `app_open`, and the app's lifecycle
/// analytics.track('lesson_done', {'level': 3});
/// ```
///
/// - `app_open` is recorded at [start] and whenever the app comes back after [sessionGap].
/// - Events wait in memory and go out every [flushEvery], when [batchSize] are waiting, and when
///   the app goes to the background. A failed send keeps them for the next try (at most
///   [maxQueued]; the oldest go first). Nothing is ever shown to the user.
/// - Before sign-in the API counts them under a random install id (kept on the device); after
///   sign-in under the user, from the token the app's client sends.
/// - Off in debug builds unless [enabled] says otherwise, so testing doesn't count as use.
class LfdAnalytics with WidgetsBindingObserver {
  LfdAnalytics({
    required this.send,
    bool? enabled,
    this.appVersion,
    this.batchSize = 20,
    this.maxQueued = 200,
    this.flushEvery = const Duration(seconds: 30),
    this.sessionGap = const Duration(minutes: 30),
    DateTime Function()? now,
    SharedPreferences? prefs,
  })  : enabled = enabled ?? kReleaseMode,
        _now = now ?? DateTime.now,
        _prefs = prefs;

  static const appOpen = 'app_open';
  static const _installKey = 'lfd_analytics_install_id';
  static final _name = RegExp(r'^[a-z][a-z0-9_]{0,47}$');

  final SendEvents send;
  final bool enabled;

  /// e.g. `1.4.0+12`; read from the app's package info when null.
  String? appVersion;
  final int batchSize;
  final int maxQueued;
  final Duration flushEvery;
  final Duration sessionGap;
  final DateTime Function() _now;

  SharedPreferences? _prefs;
  String? _installId;
  final List<Map<String, dynamic>> _queue = [];
  Timer? _timer;
  Future<void>? _sending;
  DateTime? _backgroundSince;
  bool _started = false;

  /// The random id of this install (after [start]).
  String? get installId => _installId;

  /// Events waiting to be sent.
  int get queued => _queue.length;

  /// Loads the install id, records `app_open` and starts watching the app's lifecycle.
  Future<void> start() async {
    if (_started || !enabled) return;
    _started = true;
    final prefs = _prefs ??= await SharedPreferences.getInstance();
    _installId = prefs.getString(_installKey);
    if (_installId == null) {
      final random = Random.secure();
      _installId = List.generate(16, (_) => random.nextInt(256).toRadixString(16).padLeft(2, '0')).join();
      await prefs.setString(_installKey, _installId!);
    }
    if (appVersion == null) {
      try {
        final info = await PackageInfo.fromPlatform();
        appVersion = info.buildNumber.isEmpty ? info.version : '${info.version}+${info.buildNumber}';
      } catch (_) {}
    }
    WidgetsBinding.instance.addObserver(this);
    _timer = Timer.periodic(flushEvery, (_) => flush());
    track(appOpen);
  }

  /// Records [name] (lower case, digits and `_`) with a few small [props] (strings, numbers,
  /// true/false). A bad name is a mistake in the app: it asserts in debug and is dropped.
  void track(String name, [Map<String, Object?>? props]) {
    if (!enabled) return;
    final ok = _name.hasMatch(name) &&
        (props == null || props.values.every((v) => v == null || v is String || v is num || v is bool));
    assert(ok, 'lfd_analytics: bad event "$name" or props $props');
    if (!ok) return;
    _queue.add({
      'name': name,
      'at': _now().toUtc().toIso8601String(),
      if (props != null && props.isNotEmpty) 'props': props,
    });
    if (_queue.length > maxQueued) _queue.removeRange(0, _queue.length - maxQueued);
    if (_queue.length >= batchSize) flush();
  }

  /// Sends what is waiting, [batchSize] at a time; one send at a time.
  Future<void> flush() {
    if (!enabled || _queue.isEmpty) return Future.value();
    return _sending ??= _drain().whenComplete(() => _sending = null);
  }

  Future<void> _drain() async {
    while (_queue.isNotEmpty) {
      final batch = _queue.take(batchSize).toList();
      try {
        await send({
          'events': batch,
          'install_id': _installId,
          'platform': _platform(),
          if (appVersion != null) 'app_version': appVersion,
        });
      } catch (_) {
        return; // Offline or refused: try again with the next flush.
      }
      _queue.removeRange(0, min(batch.length, _queue.length));
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused || state == AppLifecycleState.hidden) {
      _backgroundSince ??= _now();
      flush();
    } else if (state == AppLifecycleState.resumed) {
      final since = _backgroundSince;
      _backgroundSince = null;
      if (since != null && _now().difference(since) >= sessionGap) track(appOpen);
    }
  }

  /// Stops the timer and the lifecycle observer (tests, or an app that turns analytics off).
  void dispose() {
    _timer?.cancel();
    if (_started) WidgetsBinding.instance.removeObserver(this);
    _started = false;
  }

  static String _platform() {
    if (kIsWeb) return 'web';
    return switch (defaultTargetPlatform) {
      TargetPlatform.iOS => 'ios',
      TargetPlatform.android => 'android',
      TargetPlatform.macOS => 'macos',
      _ => defaultTargetPlatform.name,
    };
  }
}
