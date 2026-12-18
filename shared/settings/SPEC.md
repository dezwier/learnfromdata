# App settings spec

The App tab in every app (Talivo, Mesozoica, Encyclopia, Cycle Travels, and any new one). The shared code is [`lfd_settings`](flutter/). Each app keeps its colors and themes, its translations, and its own extra settings (Mesozoica's map style, Cycle Travels' place labels, Talivo's learning languages and notifications).

## Stored on the device

| Setting | Key (SharedPreferences) | Values | Default |
| --- | --- | --- | --- |
| Appearance | `theme_mode` | `light`, `dark`, `system` | the app's (`system`; Cycle Travels `light`; Mesozoica dark) |
| App language | `app_language` | one of the app's language codes: `en`, or a regional variant `en_US` | the first of the device's preferred languages that the app has (its regional variant if the app has that: a device in en-US gets `en_US`, one in en-GB `en`), else the app's first language; until the user picks one it follows the device |

Not synced to the account: a device keeps its own appearance and language, signed in or not.

## App

```dart
final settings = await AppSettings.load(languages: ['en', 'nl'], defaultThemeMode: ThemeMode.system);
```

in `main()` before `runApp` (the splash already knows dark or light). Provide it (`ChangeNotifierProvider.value`) and drive `MaterialApp` from it: `themeMode: settings.themeMode`, `locale: settings.locale` (null without languages: the device's).

A translated app also declares its languages to the phone, the same codes as `languages`: iOS `CFBundleLocalizations` in `ios/Runner/Info.plist` and `knownRegions` in the Xcode project (the App Store's Languages line, the per-app language in iOS Settings, the native dialogs); Android `res/xml/locales_config.xml` with `android:localeConfig` on `<application>` (the per-app language on Android 13+).

In the App tab:

| Row | Widget |
| --- | --- |
| Appearance: Light / Dark / Device | `AppearanceRow(settings: settings)`; a translated app passes its texts |
| App language (only with more than one) | `LanguageRow(settings: settings, names: {...}, leading: flag)`; an app that knows the user's language sets it with `setLanguage` instead and has no row (Talivo: the native language, else English; the learning language when the user ticks *Switch app to learning language*) |
| The app's own rows | `SettingsFormStyles.settingsRow(...)` with `densePopupField`, a `Switch`, `stepperControl`, so every row looks the same |

`SettingsFormStyles` is the same form styling in every app's settings tabs and filter sheets: `fieldDecoration`, `outlineBorder`, `finePrintStyle`, `settingsRow`, `densePopupField` with `DensePopupEntry`, `stepperControl`, `multiSelectDensePopup` with `MultiSelectPopupEntry`, `multiSelectSummary`.
