import 'package:flutter/foundation.dart';
import 'package:package_info_plus/package_info_plus.dart';

/// The installed app's version, read from the app itself (Info.plist on iPhone, the
/// manifest on Android, version.json on the web), which the build takes from
/// `version:` in pubspec.yaml. Nothing to pass at build time, so it is right in every
/// build: `flutter run`, the release script, or Xcode.
///
/// Call [load] once at launch (before runApp); then [version], [build] and [label] are
/// plain getters, for an About screen or a feedback form.
class AppVersion {
  AppVersion._();

  static String _version = '';
  static String _build = '';

  /// Reads the version once. Never throws: on failure the getters stay empty.
  static Future<void> load() async {
    try {
      final info = await PackageInfo.fromPlatform();
      _version = info.version.trim();
      _build = info.buildNumber.trim();
    } catch (error) {
      debugPrint('App version unavailable: $error');
    }
  }

  /// "1.4.6", or empty before [load].
  static String get version => _version;

  /// "50", or empty (the web has none).
  static String get build => _build;

  /// "1.4.6 (50)", "1.4.6" without a build number, empty before [load].
  static String get label =>
      _build.isEmpty || _build == _version ? _version : '$_version ($_build)';

  /// For tests.
  @visibleForTesting
  static void set(String version, [String build = '']) {
    _version = version;
    _build = build;
  }
}
