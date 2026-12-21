import 'package:firebase_auth/firebase_auth.dart';
import 'package:google_sign_in/google_sign_in.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_account/lfd_account.dart';
import 'package:mocktail/mocktail.dart';

class _Auth extends Mock implements FirebaseAuth {}

class _User extends Mock implements User {}

class _Info extends Mock implements UserInfo {}

class _Credential extends Mock implements UserCredential {}

class _Flows extends Mock implements ProviderFlows {}

class _Backend extends Mock implements AccountBackend {}

class _FakeAuthCredential extends Fake implements AuthCredential {}

void main() {
  setUpAll(() {
    registerFallbackValue(SignInMethod.google);
    registerFallbackValue(_FakeAuthCredential());
    registerFallbackValue(_User());
    registerFallbackValue(_Auth());
  });

  late _Auth auth;
  late _User user;
  late _Flows flows;
  late _Backend backend;
  late AccountController controller;

  UserInfo info(String providerId) {
    final i = _Info();
    when(() => i.providerId).thenReturn(providerId);
    return i;
  }

  void linkedTo(List<SignInMethod> methods, {List<String> others = const []}) {
    final infos = [for (final m in methods) info(m.providerId), for (final o in others) info(o)];
    when(() => user.providerData).thenReturn(infos);
  }

  FirebaseAuthException fb(String code) => FirebaseAuthException(code: code);

  setUp(() {
    auth = _Auth();
    user = _User();
    flows = _Flows();
    backend = _Backend();
    when(() => auth.userChanges()).thenAnswer((_) => const Stream.empty());
    when(() => auth.currentUser).thenReturn(user);
    when(() => auth.signOut()).thenAnswer((_) async {});
    when(() => user.email).thenReturn('me@example.com');
    when(() => user.reload()).thenAnswer((_) async {});
    when(() => user.getIdToken()).thenAnswer((_) async => 'firebase-token');
    when(() => flows.signOut()).thenAnswer((_) async {});
    when(() => backend.signedIn(any())).thenAnswer((_) async {});
    when(() => backend.signedOut()).thenAnswer((_) async {});
    controller = AccountController(
      backend: backend,
      methods: {SignInMethod.password, SignInMethod.google, SignInMethod.apple},
      auth: auth,
      flows: flows,
    );
  });

  group('linked methods', () {
    test('come from the Firebase user, ignoring unknown providers', () {
      linkedTo([SignInMethod.google], others: ['github.com']);
      expect(controller.linked, {SignInMethod.google});
      expect(controller.hasPassword, isFalse);
    });

    test('the only method cannot be unlinked', () async {
      linkedTo([SignInMethod.google]);
      expect(controller.canUnlink(SignInMethod.google), isFalse);
      await expectLater(
        controller.unlink(SignInMethod.google),
        throwsA(isA<AccountException>().having((e) => e.error, 'error', AccountError.lastMethod)),
      );
      verifyNever(() => user.unlink(any()));
    });

    test('unlink removes the provider in Firebase', () async {
      linkedTo([SignInMethod.password, SignInMethod.google]);
      when(() => user.unlink('google.com')).thenAnswer((_) async => user);
      await controller.unlink(SignInMethod.google);
      verify(() => user.unlink('google.com')).called(1);
      verify(() => user.reload()).called(1);
    });

    test('linking Google that belongs to someone else says so', () async {
      linkedTo([SignInMethod.password]);
      when(() => flows.link(user, SignInMethod.google)).thenThrow(fb('credential-already-in-use'));
      await expectLater(
        controller.link(SignInMethod.google),
        throwsA(isA<AccountException>().having((e) => e.error, 'error', AccountError.credentialInUse)),
      );
    });

    test('a closed Google sheet is not an error', () async {
      linkedTo([SignInMethod.password]);
      when(() => flows.link(user, SignInMethod.google)).thenAnswer((_) async => null);
      expect(await controller.link(SignInMethod.google), isFalse);
      expect(controller.busy, isNull);
    });
  });

  group('password', () {
    test('change needs the current password and updates Firebase, not the app', () async {
      linkedTo([SignInMethod.password]);
      when(() => user.reauthenticateWithCredential(any())).thenAnswer((_) async => _Credential());
      when(() => user.updatePassword('new-secret')).thenAnswer((_) async {});

      await expectLater(
        controller.setPassword(newPassword: 'new-secret'),
        throwsA(isA<AccountException>().having((e) => e.error, 'error', AccountError.needsPassword)),
      );
      expect(await controller.setPassword(currentPassword: 'old', newPassword: 'new-secret'), isTrue);
      verify(() => user.updatePassword('new-secret')).called(1);
      verifyZeroInteractions(backend);
    });

    test('a wrong current password is reported as such', () async {
      linkedTo([SignInMethod.password]);
      when(() => user.reauthenticateWithCredential(any())).thenThrow(fb('invalid-credential'));
      await expectLater(
        controller.setPassword(currentPassword: 'nope', newPassword: 'new-secret'),
        throwsA(isA<AccountException>()
            .having((e) => e.message, 'message', 'Your current password is wrong.')),
      );
      verifyNever(() => user.updatePassword(any()));
    });

    test('short passwords are refused before calling Firebase', () async {
      linkedTo([SignInMethod.password]);
      await expectLater(
        controller.setPassword(currentPassword: 'old', newPassword: 'short'),
        throwsA(isA<AccountException>().having((e) => e.error, 'error', AccountError.weakPassword)),
      );
      verifyNever(() => user.reauthenticateWithCredential(any()));
    });

    test('a Google-only account adds a password by linking it', () async {
      linkedTo([SignInMethod.google]);
      when(() => user.linkWithCredential(any())).thenAnswer((_) async => _Credential());
      expect(await controller.setPassword(newPassword: 'new-secret'), isTrue);
      final credential = verify(() => user.linkWithCredential(captureAny())).captured.single as AuthCredential;
      expect(credential.providerId, 'password');
      verify(() => user.reload()).called(1);
    });

    test('adding a password re-confirms with Google when Firebase asks, then retries', () async {
      linkedTo([SignInMethod.google]);
      var calls = 0;
      when(() => user.linkWithCredential(any())).thenAnswer((_) async {
        if (calls++ == 0) throw fb('requires-recent-login');
        return _Credential();
      });
      when(() => flows.reauthenticate(user, SignInMethod.google)).thenAnswer((_) async => _Credential());
      expect(await controller.setPassword(newPassword: 'new-secret'), isTrue);
      expect(calls, 2);
    });

    test('cancelling the re-confirmation cancels the change', () async {
      linkedTo([SignInMethod.apple]);
      when(() => user.linkWithCredential(any())).thenThrow(fb('requires-recent-login'));
      when(() => flows.reauthenticate(user, SignInMethod.apple)).thenAnswer((_) async => null);
      expect(await controller.setPassword(newPassword: 'new-secret'), isFalse);
      verify(() => user.linkWithCredential(any())).called(1);
    });
  });

  group('email', () {
    test('change sends a confirmation link after checking the password', () async {
      linkedTo([SignInMethod.password]);
      when(() => user.reauthenticateWithCredential(any())).thenAnswer((_) async => _Credential());
      when(() => user.verifyBeforeUpdateEmail('new@example.com')).thenAnswer((_) async {});
      expect(await controller.changeEmail(' new@example.com ', currentPassword: 'pw'), isTrue);
      verify(() => user.verifyBeforeUpdateEmail('new@example.com')).called(1);
    });

    test('a Google-only account changes email without a password', () async {
      linkedTo([SignInMethod.google]);
      when(() => user.verifyBeforeUpdateEmail(any())).thenAnswer((_) async {});
      expect(await controller.changeEmail('new@example.com'), isTrue);
      verifyNever(() => user.reauthenticateWithCredential(any()));
    });
  });

  group('session', () {
    test('Google sign-in starts the app session with the Firebase token', () async {
      final credential = _Credential();
      when(() => credential.user).thenReturn(user);
      when(() => flows.signIn(auth, SignInMethod.google)).thenAnswer((_) async => credential);
      expect(await controller.signInWith(SignInMethod.google), isTrue);
      verify(() => backend.signedIn('firebase-token')).called(1);
    });

    test('a failed session exchange signs Firebase out again', () async {
      final credential = _Credential();
      when(() => credential.user).thenReturn(user);
      when(() => auth.signInWithEmailAndPassword(email: 'me@example.com', password: 'pw'))
          .thenAnswer((_) async => credential);
      when(() => backend.signedIn(any())).thenThrow(StateError('api down'));
      await expectLater(controller.signInWithEmail(' me@example.com', 'pw'), throwsStateError);
      verify(() => auth.signOut()).called(1);
    });

    test('refresh at launch exchanges a fresh token for a new session', () async {
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh-token');
      expect(await controller.refreshSession(), isTrue);
      verify(() => backend.signedIn('fresh-token')).called(1);
      verifyNever(() => auth.signOut());
    });

    test('refresh without a Firebase user drops the app session', () async {
      when(() => auth.currentUser).thenReturn(null);
      expect(await controller.refreshSession(), isFalse);
      verify(() => backend.signedOut()).called(1);
    });

    test('refresh signs out when Firebase no longer knows the user', () async {
      when(() => user.getIdToken(true)).thenThrow(fb('user-not-found'));
      expect(await controller.refreshSession(), isFalse);
      verify(() => auth.signOut()).called(1);
      verify(() => backend.signedOut()).called(1);
    });

    test('refresh signs out when the backend refuses', () async {
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh-token');
      when(() => backend.signedIn(any()))
          .thenThrow(const AccountException(AccountError.emailInUse, 'taken'));
      expect(await controller.refreshSession(), isFalse);
      verify(() => backend.signedOut()).called(1);
    });

    test('refresh keeps the session when offline', () async {
      when(() => user.getIdToken(true)).thenThrow(fb('network-request-failed'));
      expect(await controller.refreshSession(), isTrue);
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh-token');
      when(() => backend.signedIn(any())).thenThrow(StateError('api down'));
      expect(await controller.refreshSession(), isTrue);
      verifyNever(() => auth.signOut());
    });

    test('refresh keeps the session when Firebase fails without saying the user is gone', () async {
      for (final code in ['internal-error', 'unknown', 'too-many-requests']) {
        when(() => user.getIdToken(true)).thenThrow(fb(code));
        expect(await controller.refreshSession(), isTrue);
      }
      verifyNever(() => auth.signOut());
      verifyNever(() => backend.signedOut());
    });

    test('refresh does not hold up launch when the server is slow', () async {
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh-token');
      when(() => backend.signedIn(any()))
          .thenAnswer((_) => Future.delayed(const Duration(seconds: 1)));
      expect(await controller.refreshSession(timeout: const Duration(milliseconds: 10)), isTrue);
    });

    test('password reset does not reveal unknown emails', () async {
      when(() => auth.sendPasswordResetEmail(email: 'who@example.com')).thenThrow(fb('user-not-found'));
      await controller.sendPasswordReset('who@example.com');
    });

    test('delete account deletes on the server, then signs out everywhere', () async {
      when(() => backend.deleteAccount()).thenAnswer((_) async {});
      await controller.deleteAccount();
      verifyInOrder([
        () => backend.deleteAccount(),
        () => auth.signOut(),
        () => backend.signedOut(),
      ]);
    });
  });

  test('only a cancelled Google sheet counts as cancelled', () {
    expect(
      FirebaseProviderFlows.isGoogleCancellation(
          const GoogleSignInException(code: GoogleSignInExceptionCode.canceled)),
      isTrue,
    );
    expect(
      FirebaseProviderFlows.isGoogleCancellation(
          const GoogleSignInException(code: GoogleSignInExceptionCode.clientConfigurationError)),
      isFalse,
    );
  });
}

