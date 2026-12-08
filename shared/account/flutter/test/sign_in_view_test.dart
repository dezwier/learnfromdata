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
    Set<SignUpField> fields = const {SignUpField.username},
    SocialButtons social = SocialButtons.row,
    bool resetWithDialog = true,
    VoidCallback? onSignedIn,
    Future<void> Function(SignUpDetails)? onAccountCreated,
    SignInSlotBuilder? footer,
    SignInStrings strings = const SignInStrings(),
  }) =>
      SignInView(
        account: account,
        strings: strings,
        signUpFields: fields,
        socialButtons: social,
        resetWithDialog: resetWithDialog,
        onError: errors.add,
        onNotice: notices.add,
        onSignedIn: onSignedIn,
        onAccountCreated: onAccountCreated,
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

  testWidgets('sign up with full name and username, then the app hook', (tester) async {
    SignUpDetails? created;
    await pump(
      tester,
      view(
        fields: {SignUpField.fullName, SignUpField.username},
        onAccountCreated: (details) async => created = details,
      ),
    );
    await tester.tap(find.text("Don't have an account? Sign up"));
    await tester.pumpAndSettle();
    expect(find.text('Create an account'), findsOneWidget);
    await tester.enterText(find.widgetWithText(TextField, 'Full name'), 'Rex Saurus');
    await tester.enterText(find.widgetWithText(TextField, 'Username'), 'rex');
    await tester.enterText(find.widgetWithText(TextField, 'Email'), 'rex@example.com');
    await tester.enterText(find.widgetWithText(TextField, 'Password'), 'longenough');
    await tester.tap(find.widgetWithText(ElevatedButton, 'Create account'));
    await tester.pumpAndSettle();
    verify(() => auth.createUserWithEmailAndPassword(email: 'rex@example.com', password: 'longenough')).called(1);
    verify(() => user.updateDisplayName('Rex Saurus')).called(1);
    expect(created?.username, 'rex');
    expect(created?.fullName, 'Rex Saurus');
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

  testWidgets('forgot password without a dialog asks for the email first', (tester) async {
    await pump(tester, view(resetWithDialog: false));
    await tester.tap(find.text('Forgot password?'));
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

  testWidgets('stacked: Apple\'s own button; unavailable methods are hidden', (tester) async {
    when(() => flows.isAvailable(SignInMethod.google)).thenAnswer((_) async => false);
    await pump(tester, view(social: SocialButtons.stacked));
    expect(find.text('Sign in with Apple'), findsOneWidget);
    expect(find.text('Google'), findsNothing);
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
}
