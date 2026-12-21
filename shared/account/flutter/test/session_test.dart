import 'dart:convert';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:lfd_account/lfd_account.dart';
import 'package:lfd_api/lfd_api.dart';
import 'package:mocktail/mocktail.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _Auth extends Mock implements FirebaseAuth {}

class _User extends Mock implements User {}

http.Response _json(Object body, [int status = 200]) =>
    http.Response(jsonEncode(body), status, headers: {'content-type': 'application/json'});

void main() {
  late List<http.Request> sent;
  late http.Response Function(http.Request) answer;
  late SessionStore store;
  late AccountApi api;

  setUp(() {
    SharedPreferences.setMockInitialValues({});
    sent = [];
    answer = (_) => http.Response('', 204);
    store = SessionStore();
    api = AccountApi(
      ApiClient(
        baseUrl: 'https://api.test',
        token: store.token,
        client: MockClient((request) async {
          sent.add(request);
          return answer(request);
        }),
        retryDelay: Duration.zero,
      ),
      prefix: '/api/v1',
    );
  });

  group('SessionStore', () {
    test('keeps the token in memory and on disk', () async {
      await store.saveToken('jwt');
      expect(store.cachedToken, 'jwt');
      expect(await SessionStore().token(), 'jwt');
      await store.clear();
      expect(await store.token(), isNull);
      expect(await SessionStore().reload(), isNull);
    });

    test('a user without a token is dropped', () async {
      await store.saveUser({'id': 1});
      expect(await store.user(), isNull);
      final prefs = await SharedPreferences.getInstance();
      expect(prefs.getString('current_user'), isNull);
    });

    test('the user comes back while there is a token; clearToken keeps it on disk', () async {
      final custom = SessionStore(userKey: 'user_data');
      await custom.saveToken('jwt');
      await custom.saveUser({'id': 1, 'username': 'rex'});
      expect(await custom.user(), {'id': 1, 'username': 'rex'});
      await custom.clearToken();
      final prefs = await SharedPreferences.getInstance();
      expect(prefs.getString('user_data'), isNotNull);
    });
  });

  group('AccountApi', () {
    test('exchange posts the ID token without auth and returns the grant', () async {
      await store.saveToken('old');
      answer = (_) => _json({'access_token': 'jwt', 'user': {'id': 7}, 'message': 'ok'});
      final grant = await api.exchange('fb', extra: {'native_language': 'nl'});
      expect(grant.token, 'jwt');
      expect(grant.user, {'id': 7});
      expect(sent.single.url.toString(), 'https://api.test/api/v1/auth/firebase');
      expect(sent.single.headers['Authorization'], isNull);
      expect(jsonDecode(sent.single.body), {'id_token': 'fb', 'native_language': 'nl'});
    });

    test('exchange: 409 is email in use, 401 a refusal, both AccountException', () async {
      answer = (_) => _json({'detail': 'taken', 'code': 'email_in_use'}, 409);
      await expectLater(
        api.exchange('fb'),
        throwsA(isA<AccountException>().having((e) => e.error, 'error', AccountError.emailInUse)),
      );
      answer = (_) => _json({'detail': 'bad token'}, 401);
      await expectLater(api.exchange('fb'), throwsA(isA<AccountException>()));
      answer = (_) => _json({'detail': 'down'}, 500);
      await expectLater(api.exchange('fb'), throwsA(isA<ApiException>()));
      answer = (_) => _json({'user': {'id': 1}});
      await expectLater(api.exchange('fb'), throwsA(isA<AccountException>()));
    });

    test('profile calls: check, update, delete', () async {
      await store.saveToken('jwt');
      answer = (request) => switch (request.url.path) {
            '/api/v1/auth/check-username' => _json({'available': true}),
            '/api/v1/auth/update-profile' => _json({'user': {'username': 'rex'}}),
            _ => http.Response('', 204),
          };
      expect(await api.usernameAvailable('rex'), isTrue);
      expect(sent.last.url.queryParameters, {'username': 'rex'});
      expect(await api.updateProfile(username: 'rex', avatar: 'a03', extra: {'timezone': 'offset:60'}), {'username': 'rex'});
      expect(jsonDecode(sent.last.body), {'username': 'rex', 'avatar': 'a03', 'timezone': 'offset:60'});
      expect(sent.last.method, 'PATCH');
      await api.deleteData();
      expect(sent.last.method, 'DELETE');
      expect(sent.last.url.path, '/api/v1/account/data');
      await api.deleteAccount();
      expect(sent.last.url.path, '/api/v1/account');
      expect(sent.last.headers['Authorization'], 'Bearer jwt');
    });
  });

  group('AppSession', () {
    late _Auth auth;
    late _User user;
    late DateTime now;
    late AppSession session;
    late int expired;

    setUp(() {
      auth = _Auth();
      user = _User();
      now = DateTime(2026);
      expired = 0;
      session = AppSession(
        store: store,
        api: api,
        auth: auth,
        now: () => now,
        onExpired: () => expired++,
      );
      answer = (_) => _json({'access_token': 'jwt', 'user': {'id': 7}});
    });

    test('start stores the token and the user', () async {
      final grant = await session.start('fb');
      expect(grant.user, {'id': 7});
      expect(await store.token(), 'jwt');
      expect(await store.user(), {'id': 7});
    });

    test('refresh re-exchanges a fresh Firebase token; false without a user', () async {
      when(() => auth.currentUser).thenReturn(null);
      expect(await session.refresh(), isFalse);
      when(() => auth.currentUser).thenReturn(user);
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh');
      expect(await session.refresh(), isTrue);
      expect(jsonDecode(sent.last.body), {'id_token': 'fresh'});
      answer = (_) => _json({'detail': 'no'}, 401);
      expect(await session.refresh(), isFalse);
    });

    test('refresh is false when the user is gone, and throws when nobody could say', () async {
      when(() => auth.currentUser).thenReturn(user);
      when(() => user.getIdToken(true)).thenThrow(FirebaseAuthException(code: 'user-disabled'));
      expect(await session.refresh(), isFalse);
      // No network, or Firebase having a bad moment: not a verdict on the session.
      for (final code in ['network-request-failed', 'internal-error', 'unknown', 'too-many-requests']) {
        when(() => user.getIdToken(true)).thenThrow(FirebaseAuthException(code: code));
        await expectLater(session.refresh(), throwsA(isA<FirebaseAuthException>()));
      }
      // The API down while Firebase is fine.
      when(() => user.getIdToken(true)).thenAnswer((_) async => 'fresh');
      answer = (_) => _json({'detail': 'down'}, 503);
      await expectLater(session.refresh(), throwsA(isA<ApiException>()));
    });

    test('a 401 calls onExpired, except just after the session ended on purpose', () async {
      session.unauthorized();
      expect(expired, 1);
      await session.start('fb');
      await session.endQuietly();
      expect(await store.token(), isNull);
      session.unauthorized();
      expect(expired, 1);
      now = now.add(const Duration(seconds: 9));
      session.unauthorized();
      expect(expired, 2);
      await session.end();
      session.unauthorized();
      expect(expired, 2);
      expect(await store.user(), isNull);
    });
  });

  test('accountErrorMessage', () {
    expect(accountErrorMessage(const AccountException(AccountError.network, 'Offline.')), 'Offline.');
    expect(accountErrorMessage(ApiException(400, 'Bad name')), 'Bad name');
    expect(accountErrorMessage(ApiException.network(Exception('x')), offline: 'Geen verbinding'), 'Geen verbinding');
    expect(accountErrorMessage(StateError('x'), failed: 'Mislukt'), 'Mislukt');
  });
}
