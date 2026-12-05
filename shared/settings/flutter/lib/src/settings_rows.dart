import 'package:flutter/material.dart';

import 'app_settings.dart';
import 'settings_form_styles.dart';

/// "Appearance: Light / Dark / Device", the same row in every App tab.
/// Texts default to English; a translated app passes its own.
class AppearanceRow extends StatelessWidget {
  const AppearanceRow({
    super.key,
    required this.settings,
    this.label = 'Appearance',
    this.description = 'Light, dark, or match the device.',
    this.light = 'Light',
    this.dark = 'Dark',
    this.device = 'Device',
  });

  final AppSettings settings;
  final String label;
  final String description;
  final String light;
  final String dark;
  final String device;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: settings,
      builder: (context, _) {
        final style = Theme.of(context).textTheme.bodyMedium;
        String name(ThemeMode mode) => switch (mode) {
              ThemeMode.light => light,
              ThemeMode.dark => dark,
              ThemeMode.system => device,
            };
        return SettingsFormStyles.settingsRow(
          context: context,
          label: label,
          description: description,
          control: SettingsFormStyles.densePopupField<ThemeMode>(
            context: context,
            outlineBorder: SettingsFormStyles.outlineBorder(context),
            selectedChild: Text(name(settings.themeMode),
                style: style, overflow: TextOverflow.ellipsis),
            entries: [
              for (final mode in const [ThemeMode.light, ThemeMode.dark, ThemeMode.system])
                DensePopupEntry(value: mode, child: Text(name(mode), style: style)),
            ],
            onSelected: (mode) {
              if (mode != null) settings.setThemeMode(mode);
            },
          ),
        );
      },
    );
  }
}

/// "App language", for an app with more than one UI language: [names] maps
/// each of [AppSettings.languages] to its name; [leading] can add a flag.
class LanguageRow extends StatelessWidget {
  const LanguageRow({
    super.key,
    required this.settings,
    required this.names,
    this.label = 'App language',
    this.description = 'The language of menus and buttons.',
    this.leading,
  });

  final AppSettings settings;
  final Map<String, String> names;
  final String label;
  final String description;
  final Widget Function(String code)? leading;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: settings,
      builder: (context, _) {
        final style = Theme.of(context).textTheme.bodyMedium;
        final codes = [...settings.languages]
          ..sort((a, b) => (names[a] ?? a).compareTo(names[b] ?? b));
        Widget item(String code) => Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                if (leading != null) ...[leading!(code), const SizedBox(width: 8)],
                Flexible(
                  child: Text(names[code] ?? code,
                      style: style, overflow: TextOverflow.ellipsis),
                ),
              ],
            );
        final current = settings.language ?? codes.first;
        return SettingsFormStyles.settingsRow(
          context: context,
          label: label,
          description: description,
          control: SettingsFormStyles.densePopupField<String>(
            context: context,
            outlineBorder: SettingsFormStyles.outlineBorder(context),
            selectedChild: item(current),
            entries: [for (final code in codes) DensePopupEntry(value: code, child: item(code))],
            onSelected: (code) {
              if (code != null) settings.setLanguage(code);
            },
          ),
        );
      },
    );
  }
}
