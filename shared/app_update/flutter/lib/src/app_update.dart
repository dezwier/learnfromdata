import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:package_info_plus/package_info_plus.dart';
import 'package:url_launcher/url_launcher.dart';

import 'version.dart';

/// Whether this build must be updated before it may run (SPEC.md).
///
/// [fetchPolicy] calls `GET {api}/config/app-version` with the app's own API
/// client and returns the decoded JSON. Call [start] once at launch: it checks
/// then and again each time the app returns to the foreground.
class AppUpdate extends ChangeNotifier with WidgetsBindingObserver {
  AppUpdate({
    required Future<Object?> Function() fetchPolicy,
    this.appStoreUrl,
    Future<String> Function()? installedVersion,
    Future<String> Function()? packageName,
  })  : _fetchPolicy = fetchPolicy,
        _installedVersion =
            installedVersion ?? _fromPackageInfo((i) => i.version),
        _packageName = packageName ?? _fromPackageInfo((i) => i.packageName);

  /// The app's App Store page, `https://apps.apple.com/app/id…`. Google Play's
  /// page comes from the package name.
  final String? appStoreUrl;

  final Future<Object?> Function() _fetchPolicy;
  final Future<String> Function() _installedVersion;
  final Future<String> Function() _packageName;
  bool _required = false;
  bool _started = false;

  /// Whether the installed version is older than `min_app_version`.
  bool get required => _required;

  /// Checks now and every time the app comes back to the foreground.
  void start() {
    if (_started) return;
    _started = true;
    WidgetsBinding.instance.addObserver(this);
    check();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) check();
  }

  /// Asks the backend for `min_app_version`. Any failure blocks nothing.
  Future<void> check() async {
    if (kIsWeb) return;
    String minimum;
    try {
      final policy = await _fetchPolicy();
      if (policy is! Map) return;
      minimum = (policy['min_app_version'] ?? '').toString();
    } catch (error) {
      debugPrint('App version check failed: $error');
      return;
    }
    final installed = await _installedVersion();
    final required = installed.isNotEmpty && isOlderThan(installed, minimum);
    if (required != _required) {
      _required = required;
      notifyListeners();
    }
  }

  /// Opens the app's page in the App Store or Google Play.
  Future<void> openStore() async {
    final Uri url;
    if (defaultTargetPlatform == TargetPlatform.iOS ||
        defaultTargetPlatform == TargetPlatform.macOS) {
      final store = appStoreUrl;
      if (store == null || store.isEmpty) return;
      url = Uri.parse(store);
    } else {
      url = Uri.https('play.google.com', '/store/apps/details', {
        'id': await _packageName(),
      });
    }
    await launchUrl(url, mode: LaunchMode.externalApplication);
  }

  @override
  void dispose() {
    if (_started) WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  static Future<String> Function() _fromPackageInfo(
    String Function(PackageInfo info) field,
  ) =>
      () async {
        try {
          return field(await PackageInfo.fromPlatform()).trim();
        } catch (_) {
          return '';
        }
      };
}
