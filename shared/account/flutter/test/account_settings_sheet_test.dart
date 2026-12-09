import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_account/lfd_account.dart';

void main() {
  late List<String> messages;
  late List<({String? username, String fullName, String? avatar})> saved;
  late Future<bool> Function(String) available;

  setUp(() {
    messages = [];
    saved = [];
    available = (_) async => true;
  });

  Future<void> open(WidgetTester tester, {Future<void> Function()? failSave, int initialTab = 1}) async {
    tester.view.physicalSize = const Size(800, 1600);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () => showModalBottomSheet<void>(
              context: context,
              isScrollControlled: true,
              builder: (_) => AccountSettingsSheet(
                initialTab: initialTab,
                appTab: const Text('app tab'),
                accountTab: const Text('account tab'),
                extraTabs: const [SettingsSheetTab('Integrations', Text('integrations'))],
                onMessage: (m, {required error}) => messages.add(m),
                profile: ProfileSettings(
                  username: 'rex',
                  fullName: 'Rex',
                  avatar: 'a01',
                  avatarSeed: 7,
                  isUsernameAvailable: (name) => available(name),
                  save: ({String? username, required String fullName, String? avatar}) async {
                    await failSave?.call();
                    saved.add((username: username, fullName: fullName, avatar: avatar));
                  },
                ),
              ),
            ),
            child: const Text('open'),
          ),
        ),
      ),
    ));
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();
  }

  testWidgets('tabs App, Profile, Account and the app\'s; Save only on Profile', (tester) async {
    await open(tester, initialTab: 0);
    expect(find.text('Settings'), findsOneWidget);
    for (final tab in ['App', 'Profile', 'Account', 'Integrations']) {
      expect(find.text(tab), findsOneWidget);
    }
    expect(find.text('app tab'), findsOneWidget);
    expect(find.text('Save'), findsNothing);
    await tester.tap(find.text('Profile'));
    await tester.pumpAndSettle();
    expect(find.byType(LfdAvatar), findsOneWidget);
    expect(find.text('Save'), findsOneWidget);
  });

  testWidgets('a taken username: checked after typing, then Save refuses', (tester) async {
    available = (_) async => false;
    await open(tester);
    await tester.enterText(find.widgetWithText(TextField, 'Username'), 'trex');
    await tester.pump(const Duration(milliseconds: 600));
    await tester.pumpAndSettle();
    expect(find.text('Username taken'), findsOneWidget);
    await tester.tap(find.text('Save'));
    await tester.pumpAndSettle();
    expect(saved, isEmpty);
    expect(find.text('Username taken'), findsNWidgets(2));
  });

  testWidgets('too short a username is refused before any check', (tester) async {
    await open(tester);
    await tester.enterText(find.widgetWithText(TextField, 'Username'), 'ab');
    await tester.tap(find.text('Save'));
    await tester.pumpAndSettle();
    expect(find.text('Username must be at least 3 characters'), findsOneWidget);
    expect(saved, isEmpty);
  });

  testWidgets('Save sends a changed username and the name, says so, closes', (tester) async {
    await open(tester);
    await tester.enterText(find.widgetWithText(TextField, 'Username'), 'trex');
    await tester.enterText(find.widgetWithText(TextField, 'Full name'), ' Tyrannosaurus ');
    await tester.pump(const Duration(milliseconds: 600));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Save'));
    await tester.pumpAndSettle();
    expect(saved.single.username, 'trex');
    expect(saved.single.fullName, 'Tyrannosaurus');
    expect(saved.single.avatar, isNull);
    expect(messages, ['Profile saved']);
    expect(find.text('Settings'), findsNothing);
  });

  testWidgets('an unchanged username is not sent; a failed save stays open with the error', (tester) async {
    await open(tester, failSave: () async => throw const AccountException(AccountError.unknown, 'Nope.'));
    await tester.tap(find.text('Save'));
    await tester.pumpAndSettle();
    expect(find.text('Nope.'), findsOneWidget);
    expect(find.text('Settings'), findsOneWidget);
  });

  testWidgets('tapping the avatar opens the picker; a new pick is saved', (tester) async {
    await open(tester);
    expect(find.byType(AvatarPicker), findsNothing);
    await tester.tap(find.byKey(const ValueKey('profile-avatar')));
    await tester.pumpAndSettle();
    expect(find.byType(AvatarPicker), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('avatar-a07')));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Save'));
    await tester.pumpAndSettle();
    expect(saved.single.avatar, 'a07');
    expect(saved.single.username, isNull);
  });
}
