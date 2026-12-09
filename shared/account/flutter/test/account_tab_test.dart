import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_account/lfd_account.dart';
import 'package:mocktail/mocktail.dart';

class _Auth extends Mock implements FirebaseAuth {}

class _User extends Mock implements User {}

class _Info extends Mock implements UserInfo {}

class _Flows extends Mock implements ProviderFlows {}

class _Backend extends Mock implements AccountBackend {}

void main() {
  setUpAll(() => registerFallbackValue(SignInMethod.google));

  late _Auth auth;
  late _User user;
  late _Flows flows;
  late _Backend backend;
  late AccountController account;

  void linkedTo(List<SignInMethod> methods) {
    final infos = [
      for (final m in methods) (_Info()..providerIdIs(m.providerId)),
    ];
    when(() => user.providerData).thenReturn(infos);
  }

  setUp(() {
    auth = _Auth();
    user = _User();
    flows = _Flows();
    backend = _Backend();
    when(() => auth.userChanges()).thenAnswer((_) => const Stream.empty());
    when(() => auth.currentUser).thenReturn(user);
    when(() => auth.signOut()).thenAnswer((_) async {});
    when(() => user.email).thenReturn('me@example.com');
    when(() => flows.signOut()).thenAnswer((_) async {});
    when(() => flows.isAvailable(any())).thenAnswer(
      (call) async => call.positionalArguments.first != SignInMethod.apple,
    );
    when(() => backend.signedOut()).thenAnswer((_) async {});
    when(() => backend.deleteData()).thenAnswer((_) async {});
    account = AccountController(
      backend: backend,
      methods: {SignInMethod.password, SignInMethod.google, SignInMethod.apple},
      auth: auth,
      flows: flows,
    );
  });

  Future<void> pump(WidgetTester tester, Widget tab) async {
    tester.view.physicalSize = const Size(800, 2400);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(home: Scaffold(body: tab)));
    await tester.pumpAndSettle();
  }

  testWidgets('shows email, password and the methods this device can use',
      (tester) async {
    linkedTo([SignInMethod.password, SignInMethod.google]);
    await pump(tester, AccountTab(account: account, deleteDataBody: 'Your rides go.'));
    expect(find.text('me@example.com'), findsOneWidget);
    expect(find.text('Change password'), findsOneWidget);
    expect(find.text('Google'), findsOneWidget);
    // Not available on this device and not linked: hidden.
    expect(find.text('Apple'), findsNothing);
    expect(find.text('Unlink'), findsNWidgets(2));
  });

  testWidgets('a Google-only account: Add on the password row, Only method',
      (tester) async {
    linkedTo([SignInMethod.google]);
    await pump(
      tester,
      AccountTab(
        account: account,
        deleteDataBody: '',
        hideCredentialsUntilPassword: true,
      ),
    );
    expect(find.text('Only method'), findsOneWidget);
    expect(find.text('New password'), findsNothing);
    await tester.tap(find.text('Add'));
    await tester.pumpAndSettle();
    expect(find.text('New password'), findsOneWidget);
    expect(find.text('Add password'), findsOneWidget);
  });

  testWidgets('delete data asks for the typed phrase, then runs the app hook',
      (tester) async {
    linkedTo([SignInMethod.password]);
    var hook = 0;
    await pump(
      tester,
      AccountTab(
        account: account,
        deleteDataBody: 'Your rides go.',
        onDataDeleted: () => hook++,
      ),
    );
    await tester.tap(find.text('Delete data'));
    await tester.pumpAndSettle();
    expect(find.text('Your rides go.'), findsOneWidget);
    final delete = find.widgetWithText(TextButton, 'Delete');
    expect(tester.widget<TextButton>(delete).onPressed, isNull);
    await tester.enterText(find.byType(TextField).last, 'DELETE DATA');
    await tester.pump();
    await tester.tap(delete);
    await tester.pumpAndSettle();
    verify(() => backend.deleteData()).called(1);
    expect(hook, 1);
    expect(find.text('Your data was deleted.'), findsOneWidget);
  });

  testWidgets('different new passwords: an error, nothing sent', (tester) async {
    linkedTo([SignInMethod.password]);
    final messages = <String>[];
    await pump(
      tester,
      AccountTab(
        account: account,
        deleteDataBody: '',
        strings: const AccountStrings(passwordsDiffer: 'Niet gelijk.'),
        onMessage: (m, {required error}) => messages.add('$error $m'),
      ),
    );
    await tester.enterText(find.widgetWithText(TextField, 'New password'), 'abcdefgh1');
    await tester.enterText(find.widgetWithText(TextField, 'Confirm new password'), 'other1234');
    await tester.tap(find.text('Change password'));
    await tester.pumpAndSettle();
    expect(messages, ['true Niet gelijk.']);
  });

  testWidgets('typed fields survive switching tabs', (tester) async {
    linkedTo([SignInMethod.password]);
    await pump(
      tester,
      DefaultTabController(
        length: 2,
        child: Column(children: [
          const TabBar(tabs: [Tab(text: 'Account'), Tab(text: 'Other')]),
          Expanded(
            child: TabBarView(children: [
              AccountTab(account: account, deleteDataBody: ''),
              const Text('other'),
            ]),
          ),
        ]),
      ),
    );
    await tester.enterText(find.widgetWithText(TextField, 'New password'), 'typed123');
    await tester.tap(find.text('Other'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Account'));
    await tester.pumpAndSettle();
    expect(find.text('typed123'), findsOneWidget);
  });

  testWidgets('ProfileTab: avatar, username, name, extra fields', (tester) async {
    await pump(
      tester,
      ProfileTab(
        avatar: 'a05',
        onAvatarChanged: (_) {},
        usernameController: TextEditingController(text: 'dino'),
        fullNameController: TextEditingController(),
        usernameError: 'Already taken',
        extraFields: const [TextField(key: Key('bio'))],
      ),
    );
    expect(find.byType(LfdAvatar), findsOneWidget);
    expect(find.text('dino'), findsOneWidget);
    expect(find.text('Already taken'), findsOneWidget);
    expect(find.byKey(const Key('bio')), findsOneWidget);
  });
}

extension on _Info {
  void providerIdIs(String id) => when(() => providerId).thenReturn(id);
}
