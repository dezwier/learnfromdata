import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_account/lfd_account.dart';
import 'package:mocktail/mocktail.dart';

class _Auth extends Mock implements FirebaseAuth {}

class _User extends Mock implements User {}

class _Credential extends Mock implements UserCredential {}

class _Flows extends Mock implements ProviderFlows {}

class _Backend extends Mock implements AccountBackend {}

void main() {
  setUpAll(() {
    registerFallbackValue(SignInMethod.google);
    registerFallbackValue(_Auth());
  });

  late _Auth auth;
  late _User user;
  late _Flows flows;
  late _Backend backend;
  late AccountController account;
  late List<String> errors;
  late List<String> notices;

  setUp(() {
    auth = _Auth();
    user = _User();
    flows = _Flows();
    backend = _Backend();
    errors = [];
    notices = [];
    final credential = _Credential();
    when(() => credential.user).thenReturn(user);
    when(() => user.getIdToken()).thenAnswer((_) async => 'fb');
    when(() => user.updateDisplayName(any())).thenAnswer((_) async {});
    when(() => auth.userChanges()).thenAnswer((_) => const Stream.empty());
    when(() => auth.currentUser).thenReturn(null);
    when(() => auth.signOut()).thenAnswer((_) async {});
    when(() => auth.signInWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenAnswer((_) async => credential);
    when(() => auth.createUserWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenAnswer((_) async => credential);
    when(() => auth.sendPasswordResetEmail(email: any(named: 'email'))).thenAnswer((_) async {});
    when(() => flows.isAvailable(any())).thenAnswer((_) async => true);
    when(() => flows.signIn(any(), any())).thenAnswer((_) async => null);
    when(() => backend.signedIn(any())).thenAnswer((_) async {});
    account = AccountController(
      backend: backend,
      methods: {SignInMethod.password, SignInMethod.google, SignInMethod.apple},
      auth: auth,
      flows: flows,
    );
  });

  Future<void> pump(WidgetTester tester, Widget view) async {
    tester.view.physicalSize = const Size(800, 1600);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(home: Scaffold(body: view)));
    await tester.pumpAndSettle();
  }

  SignInView view({
    VoidCallback? onSignedIn,
    Future<void> Function(String username)? saveUsername,
    SignInSlotBuilder? footer,
    SignInStrings strings = const SignInStrings(),
  }) =>
      SignInView(
        account: account,
        strings: strings,
        onError: errors.add,
        onNotice: notices.add,
        onSignedIn: onSignedIn,
        saveUsername: saveUsername,
        footer: footer,
      );

  testWidgets('signs in with email and password, then tells the app', (tester) async {
    var signedIn = 0;
    await pump(tester, view(onSignedIn: () => signedIn++));
    expect(find.text('Welcome back'), findsOneWidget);
    expect(find.text('Google'), findsOneWidget);
    expect(find.text('Apple'), findsOneWidget);
    await tester.enterText(find.widgetWithText(TextField, 'Email'), ' me@example.com ');
    await tester.enterText(find.widgetWithText(TextField, 'Password'), 'secret123');
    await tester.tap(find.widgetWithText(ElevatedButton, 'Sign in'));
    await tester.pumpAndSettle();
    verify(() => auth.signInWithEmailAndPassword(email: 'me@example.com', password: 'secret123')).called(1);
    verify(() => backend.signedIn('fb')).called(1);
    expect(signedIn, 1);
    expect(errors, isEmpty);
  });

  testWidgets('empty fields: the app string, nothing sent', (tester) async {
    await pump(tester, view(strings: const SignInStrings(fillAllFields: 'Vul alles in')));
    await tester.tap(find.widgetWithText(ElevatedButton, 'Sign in'));
    await tester.pumpAndSettle();
    expect(errors, ['Vul alles in']);
    verifyNever(() => auth.signInWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')));
  });

  testWidgets('a Firebase error becomes its message', (tester) async {
    when(() => auth.signInWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenThrow(FirebaseAuthException(code: 'wrong-password'));
    await pump(tester, view());
    await tester.enterText(find.widgetWithText(TextField, 'Email'), 'me@example.com');
    await tester.enterText(find.widgetWithText(TextField, 'Password'), 'nope');
    await tester.tap(find.widgetWithText(ElevatedButton, 'Sign in'));
    await tester.pumpAndSettle();
    expect(errors, ['The email or password is wrong.']);
  });

  Future<void> fillSignUp(WidgetTester tester, {String username = 'rex'}) async {
    await tester.tap(find.text("Don't have an account? Sign up"));
    await tester.pumpAndSettle();
    expect(find.text('Create an account'), findsOneWidget);
    await tester.enterText(find.widgetWithText(TextField, 'Username'), username);
    await tester.enterText(find.widgetWithText(TextField, 'Email'), 'rex@example.com');
    await tester.enterText(find.widgetWithText(TextField, 'Password'), 'longenough');
    await tester.tap(find.widgetWithText(ElevatedButton, 'Create account'));
    await tester.pumpAndSettle();
  }

  testWidgets('sign up: the account, then the chosen username saved', (tester) async {
    final saved = <String>[];
    var signedIn = 0;
    await pump(tester, view(saveUsername: (name) async => saved.add(name), onSignedIn: () => signedIn++));
    await fillSignUp(tester);
    verify(() => auth.createUserWithEmailAndPassword(email: 'rex@example.com', password: 'longenough')).called(1);
    verify(() => user.updateDisplayName('rex')).called(1);
    expect(saved, ['rex']);
    expect(signedIn, 1);
    expect(errors, isEmpty);
  });

  testWidgets('sign up: a too short username creates nothing', (tester) async {
    await pump(tester, view(saveUsername: (_) async {}));
    await fillSignUp(tester, username: 'ab');
    expect(errors, ['Username must be at least 3 characters']);
    verifyNever(
        () => auth.createUserWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')));
  });

  testWidgets('sign up: a refused username is said, the account stays signed in', (tester) async {
    var signedIn = 0;
    await pump(
      tester,
      view(
          saveUsername: (_) async => throw const AccountException(AccountError.unknown, 'Username taken'),
          onSignedIn: () => signedIn++),
    );
    await fillSignUp(tester);
    expect(errors, ['Username taken']);
    expect(signedIn, 1);
  });

  testWidgets('sign up with an existing email and its password signs in, keeping its username', (tester) async {
    final saved = <String>[];
    var signedIn = 0;
    when(() => auth.createUserWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenThrow(FirebaseAuthException(code: 'email-already-in-use'));
    await pump(tester, view(saveUsername: (name) async => saved.add(name), onSignedIn: () => signedIn++));
    await fillSignUp(tester);
    verify(() => auth.signInWithEmailAndPassword(email: 'rex@example.com', password: 'longenough')).called(1);
    verify(() => backend.signedIn('fb')).called(1);
    verifyNever(() => user.updateDisplayName(any()));
    expect(saved, isEmpty);
    expect(signedIn, 1);
    expect(errors, isEmpty);
  });

  testWidgets('sign up with an existing email and another password says so', (tester) async {
    var signedIn = 0;
    when(() => auth.createUserWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenThrow(FirebaseAuthException(code: 'email-already-in-use'));
    when(() => auth.signInWithEmailAndPassword(email: any(named: 'email'), password: any(named: 'password')))
        .thenThrow(FirebaseAuthException(code: 'invalid-credential'));
    await pump(tester, view(saveUsername: (_) async {}, onSignedIn: () => signedIn++));
    await fillSignUp(tester);
    expect(errors, [
      'This email already has an account, with another password or with Google or Apple. Sign in instead.',
    ]);
    expect(signedIn, 0);
    verifyNever(() => backend.signedIn(any()));
  });

  testWidgets('no saveUsername: no Username field', (tester) async {
    await pump(tester, view());
    await tester.tap(find.text("Don't have an account? Sign up"));
    await tester.pumpAndSettle();
    expect(find.widgetWithText(TextField, 'Username'), findsNothing);
  });

  testWidgets('forgot password: the dialog, prefilled, then the neutral notice', (tester) async {
    await pump(tester, view());
    await tester.enterText(find.widgetWithText(TextField, 'Email'), 'me@example.com');
    await tester.tap(find.text('Forgot password?'));
    await tester.pumpAndSettle();
    expect(find.text('Reset password'), findsOneWidget);
    await tester.tap(find.text('Send reset link'));
    await tester.pumpAndSettle();
    verify(() => auth.sendPasswordResetEmail(email: 'me@example.com')).called(1);
    expect(notices, ['If an account exists for that email, we sent a reset link.']);
  });

  testWidgets('forgot password with the email left empty sends nothing', (tester) async {
    await pump(tester, view());
    await tester.tap(find.text('Forgot password?'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Send reset link'));
    await tester.pumpAndSettle();
    expect(errors, ['Enter your email first']);
    verifyNever(() => auth.sendPasswordResetEmail(email: any(named: 'email')));
  });

  testWidgets('a cancelled Google sheet shows nothing', (tester) async {
    var signedIn = 0;
    await pump(tester, view(onSignedIn: () => signedIn++));
    await tester.tap(find.text('Google'));
    await tester.pumpAndSettle();
    verify(() => flows.signIn(auth, SignInMethod.google)).called(1);
    expect(signedIn, 0);
    expect(errors, isEmpty);
  });

  testWidgets('unavailable methods are hidden', (tester) async {
    when(() => flows.isAvailable(SignInMethod.google)).thenAnswer((_) async => false);
    await pump(tester, view());
    expect(find.text('Apple'), findsOneWidget);
    expect(find.text('Google'), findsNothing);
  });

  testWidgets('no Google or Apple: no divider', (tester) async {
    when(() => flows.isAvailable(any())).thenAnswer((_) async => false);
    await pump(tester, view());
    expect(find.text('Or continue with'), findsNothing);
  });

  testWidgets('a footer slot can fill the fields', (tester) async {
    await pump(
      tester,
      view(
        footer: (context, state, signUp) => TextButton(
          onPressed: () => state.fill(email: 'test@example.com', password: 'pw', username: 'tester'),
          child: Text(signUp ? 'fill up' : 'fill in'),
        ),
      ),
    );
    await tester.tap(find.text('fill in'));
    await tester.pump();
    expect(find.text('test@example.com'), findsOneWidget);
  });

  testWidgets('with the keyboard up the header, the tabs and the form scroll as one', (tester) async {
    tester.view.physicalSize = const Size(400, 320);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: SignInView(account: account, header: const SizedBox(height: 120, child: Text('logo'))),
      ),
    ));
    await tester.pumpAndSettle();

    final top = tester.getTopLeft(find.text('logo')).dy;
    await tester.drag(find.byType(Tab).first, const Offset(0, -100));
    await tester.pumpAndSettle();
    // Less the touch slop.
    expect(tester.getTopLeft(find.text('logo')).dy, lessThan(top - 50));
  });

  testWidgets('typing with the keyboard up: the form rises until its button is above the keyboard', (tester) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(400, 800);
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: SignInView(account: account, header: const SizedBox(height: 300, child: Text('logo'))),
      ),
    ));
    await tester.pumpAndSettle();

    await tester.tap(find.byType(TextField).first);
    // The keyboard takes the lower part of the screen.
    tester.view.physicalSize = const Size(400, 420);
    await tester.pumpAndSettle();

    final button = tester.getRect(find.widgetWithText(ElevatedButton, 'Sign in'));
    expect(button.bottom, lessThanOrEqualTo(420 - 12));
    expect(tester.getRect(find.byType(TextField).first).top, greaterThanOrEqualTo(0));
  });
}
