/// Crash reporting for the Learn from Data apps: Sentry, errors only (see ../SPEC.md).
library;

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:sentry_flutter/sentry_flutter.dart';

/// Sentry on the free plan: errors only, nothing about the user, off in debug.
class LfdErrors {
  LfdErrors._();

  static bool _on = false;

  /// Whether errors are being reported.
  static bool get isOn => _on;

  /// `runApp(app)` with crash reporting; the last thing in `main()`.
  ///
  /// [release] defaults to Sentry's `<package>@<version>+<build>` from the
  /// app's own version. Without a [dsn], or in a debug build, this is a plain
  /// `runApp`.
  static Future<void> run(
    Widget app, {
    required String dsn,
    String? release,
  }) async {
    if (dsn.trim().isEmpty || kDebugMode) {
      runApp(app);
      return;
    }
    _on = true;
    await SentryFlutter.init(
      (options) => configure(options, dsn: dsn.trim(), release: release),
      appRunner: () => runApp(app),
    );
  }

  /// The options [run] uses: errors only, nothing that costs or identifies.
  @visibleForTesting
  static void configure(
    SentryFlutterOptions options, {
    required String dsn,
    String? release,
  }) {
    if (release != null) options.release = release;
    options
      ..dsn = dsn
      ..environment = 'production'
      ..sendDefaultPii = false
      ..tracesSampleRate = 0
      ..enableAutoPerformanceTracing = false
      ..enableAutoSessionTracking = false
      ..attachScreenshot = false
      ..attachViewHierarchy = false
      ..enableUserInteractionBreadcrumbs = false;
  }

  /// Report an error the app caught but still wants to see.
  static Future<void> capture(Object error, [StackTrace? stackTrace]) async {
    if (_on) await Sentry.captureException(error, stackTrace: stackTrace);
  }
}
