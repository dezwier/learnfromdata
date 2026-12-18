import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// The App tab's settings, kept on the device: appearance and, for an app
/// that is translated, the UI language. See ../../SPEC.md.
///
/// Load it before `runApp`, so the first frame (and the splash) already has
/// the right brightness and language.
class AppSettings extends ChangeNotifier {
  AppSettings._(
    this._prefs, {
    required this.languages,
    required ThemeMode themeMode,
    String? language,
  })  : _themeMode = themeMode,
        _language = language;

  /// Preference keys (Talivo and Mesozoica used these before; values stay).
  static const themeModeKey = 'theme_mode';
  static const languageKey = 'app_language';

  /// Null for [AppSettings.fixed]: nothing is saved.
  final SharedPreferences? _prefs;

  /// Settings that are not saved, for tests and previews.
  AppSettings.fixed({
    ThemeMode themeMode = ThemeMode.system,
    this.languages = const [],
    String? language,
  })  : _prefs = null,
        _themeMode = themeMode,
        _language = language ?? (languages.isEmpty ? null : languages.first);

  /// UI languages the app is translated into, as `en` or, for a regional
  /// variant, `en_US`; the first is the fallback. Empty: the app has no
  /// language setting.
  final List<String> languages;

  ThemeMode _themeMode;
  String? _language;

  /// [defaultThemeMode] applies until the user picks one. [deviceLanguages]
  /// is for tests (`en_US`, `fr`); it defaults to the device's preferred
  /// languages, in order.
  static Future<AppSettings> load({
    List<String> languages = const [],
    ThemeMode defaultThemeMode = ThemeMode.system,
    List<String>? deviceLanguages,
  }) async {
    final prefs = await SharedPreferences.getInstance();
    final themeMode =
        parseThemeMode(prefs.getString(themeModeKey)) ?? defaultThemeMode;
    String? language;
    if (languages.isNotEmpty) {
      final stored = prefs.getString(languageKey);
      if (stored != null && languages.contains(stored)) {
        language = stored;
      } else {
        final device = deviceLanguages ??
            [
              for (final l in WidgetsBinding.instance.platformDispatcher.locales)
                _code(l),
            ];
        // Until the user picks one: the first of the device's preferred
        // languages that the app has (French then German: German), its
        // regional variant if the app has that (en_US), else the language (en).
        language = stored == null
            ? _match(device, languages) ?? languages.first
            : languages.first;
        if (stored != null) await prefs.setString(languageKey, language);
      }
    }
    return AppSettings._(prefs,
        languages: languages, themeMode: themeMode, language: language);
  }

  ThemeMode get themeMode => _themeMode;

  Future<void> setThemeMode(ThemeMode mode) async {
    if (_themeMode == mode) return;
    _themeMode = mode;
    notifyListeners();
    await _prefs?.setString(themeModeKey, mode.name);
  }

  /// Whether the app is dark now, for [platform] brightness (before MaterialApp, e.g. the splash).
  bool isDark(Brightness platform) => switch (_themeMode) {
        ThemeMode.light => false,
        ThemeMode.dark => true,
        ThemeMode.system => platform == Brightness.dark,
      };

  /// The UI language code; null when the app has no language setting.
  String? get language => _language;

  /// For `MaterialApp.locale`; null (the device's) when the app has no language setting.
  Locale? get locale => _language == null ? null : localeOf(_language!);

  List<Locale> get supportedLocales => [for (final code in languages) localeOf(code)];

  /// `en_US` is Locale('en', 'US'), `en` is Locale('en').
  static Locale localeOf(String code) {
    final parts = code.split('_');
    return Locale(parts.first, parts.length > 1 ? parts[1] : null);
  }

  static String _code(Locale l) => l.countryCode == null || l.countryCode!.isEmpty
      ? l.languageCode
      : '${l.languageCode}_${l.countryCode}';

  static String? _match(List<String> device, List<String> languages) {
    for (final code in device) {
      if (languages.contains(code)) return code;
      final base = code.split(RegExp('[_-]')).first;
      if (languages.contains(base)) return base;
    }
    return null;
  }

  Future<void> setLanguage(String code) async {
    if (!languages.contains(code) || code == _language) return;
    _language = code;
    notifyListeners();
    await _prefs?.setString(languageKey, code);
  }

  static ThemeMode? parseThemeMode(String? raw) => switch (raw) {
        'light' => ThemeMode.light,
        'dark' => ThemeMode.dark,
        'system' => ThemeMode.system,
        _ => null,
      };
}
