import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_settings/lfd_settings.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('theme: default until chosen, then saved', () async {
    SharedPreferences.setMockInitialValues({});
    final s = await AppSettings.load(defaultThemeMode: ThemeMode.light);
    expect(s.themeMode, ThemeMode.light);
    await s.setThemeMode(ThemeMode.dark);
    final again = await AppSettings.load();
    expect(again.themeMode, ThemeMode.dark);
    expect(again.isDark(Brightness.light), isTrue);
  });

  test('theme: reads the values Talivo and Mesozoica stored', () async {
    SharedPreferences.setMockInitialValues({'theme_mode': 'system'});
    final s = await AppSettings.load(defaultThemeMode: ThemeMode.dark);
    expect(s.themeMode, ThemeMode.system);
    expect(s.isDark(Brightness.dark), isTrue);
  });

  test('no languages: no language setting', () async {
    SharedPreferences.setMockInitialValues({});
    final s = await AppSettings.load();
    expect(s.locale, isNull);
    await s.setLanguage('nl');
    expect(s.language, isNull);
  });

  test('language: first device language the app has, stored after, invalid falls back', () async {
    SharedPreferences.setMockInitialValues({});
    var s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['nl']);
    expect(s.locale, const Locale('nl'));
    s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['fr', 'nl']);
    expect(s.language, 'nl');
    s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['fr']);
    expect(s.language, 'en');
    await s.setLanguage('nl');
    s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['en']);
    expect(s.language, 'nl');
    SharedPreferences.setMockInitialValues({'app_language': 'xx'});
    s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['nl']);
    expect(s.language, 'en');
    expect((await SharedPreferences.getInstance()).getString('app_language'), 'en');
  });

  test('language: a regional variant when the app has it, else the language', () async {
    const langs = ['en', 'en_US', 'nl', 'nl_NL', 'pt', 'pt_PT'];
    Future<AppSettings> device(List<String> d) async {
      SharedPreferences.setMockInitialValues({});
      return AppSettings.load(languages: langs, deviceLanguages: d);
    }

    expect((await device(['en_US'])).language, 'en_US');
    expect((await device(['en_US'])).locale, const Locale('en', 'US'));
    expect((await device(['en_GB'])).language, 'en');
    expect((await device(['nl_BE'])).language, 'nl');
    expect((await device(['nl_NL'])).language, 'nl_NL');
    expect((await device(['pt_BR'])).language, 'pt');
    expect((await device(['fr_FR', 'pt_PT'])).language, 'pt_PT');
    expect((await device(['nl'])).language, 'nl');
    final s = await device(['en']);
    expect(s.supportedLocales, contains(const Locale('pt', 'PT')));
    await s.setLanguage('nl_NL');
    expect(s.locale, const Locale('nl', 'NL'));
  });

  test('fixed: not saved', () async {
    final s = AppSettings.fixed(languages: ['en', 'nl']);
    expect(s.language, 'en');
    await s.setThemeMode(ThemeMode.dark);
    expect(s.themeMode, ThemeMode.dark);
  });

  testWidgets('rows change the settings', (tester) async {
    SharedPreferences.setMockInitialValues({});
    final s = await AppSettings.load(languages: ['en', 'nl'], deviceLanguages: ['en']);
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: Column(children: [
          AppearanceRow(settings: s),
          LanguageRow(settings: s, names: const {'en': 'English', 'nl': 'Nederlands'}),
        ]),
      ),
    ));
    expect(find.text('Device'), findsOneWidget);
    await tester.tap(find.text('Device'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Dark').last);
    await tester.pumpAndSettle();
    expect(s.themeMode, ThemeMode.dark);
    await tester.tap(find.text('English'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Nederlands').last);
    await tester.pumpAndSettle();
    expect(s.language, 'nl');
  });
}
