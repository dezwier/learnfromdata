import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:lfd_api/lfd_api.dart';

http.Response json(Object body, int status, {Map<String, String> headers = const {}}) =>
    http.Response(jsonEncode(body), status, headers: {'content-type': 'application/json', ...headers});

void main() {
  group('requests', () {
    test('joins paths, sends the token, the app headers and JSON', () async {
      late http.Request seen;
      final api = ApiClient(
        baseUrl: 'https://api.test/api/v1',
        token: () => 'abc',
        headers: () => {'X-Client-Key': 'k'},
        client: MockClient((request) async {
          seen = request;
          return json({'ok': true}, 200);
        }),
      );
      expect(await api.post('items', body: {'name': 'x'}, query: {'q': '1'}), {'ok': true});
      expect(seen.url.toString(), 'https://api.test/api/v1/items?q=1');
      expect(seen.headers['Authorization'], 'Bearer abc');
      expect(seen.headers['X-Client-Key'], 'k');
      expect(seen.headers['Content-Type'], startsWith('application/json'));
      expect(jsonDecode(seen.body), {'name': 'x'});
    });

    test('skipAuth sends no token; a full URL is kept', () async {
      late http.Request seen;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        token: () => 'abc',
        client: MockClient((request) async {
          seen = request;
          return http.Response('', 204);
        }),
      );
      expect(await api.get('https://cdn.test/a.png', skipAuth: true), isNull);
      expect(seen.url.toString(), 'https://cdn.test/a.png');
      expect(seen.headers.containsKey('Authorization'), isFalse);
    });

    test('a per-call client wins', () async {
      final api = ApiClient(baseUrl: 'https://api.test', client: MockClient((_) async => http.Response('', 500)));
      final response = await api.send('POST', '/x',
          client: MockClient((_) async => http.Response('fine', 200)));
      expect(response.body, 'fine');
    });
  });

  group('errors', () {
    test('the lfd-api shape: detail, code, retry_after', () async {
      final api = ApiClient(
        baseUrl: 'https://api.test',
        client: MockClient((_) async =>
            json({'detail': 'Slow down', 'code': 'ai_user_limit', 'retry_after': 3600}, 429)),
      );
      final error = await api.post('/ask').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.status, 429);
      expect(error.isRateLimited, isTrue);
      expect(error.isAiLimit, isTrue);
      expect(error.message, 'Slow down');
      expect(error.retryAfter, const Duration(hours: 1));
    });

    test("Encyclopia's shape: code, message, details.retry_after; or the header", () async {
      var body = <String, Object?>{'code': 'rate_limited', 'message': 'Later', 'details': {'retry_after': 30}};
      final api = ApiClient(
        baseUrl: 'https://api.test',
        client: MockClient((_) async => json(body, 429, headers: {'retry-after': '12'})),
      );
      var error = await api.get('/x').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.code, 'rate_limited');
      expect(error.message, 'Later');
      expect(error.retryAfter, const Duration(seconds: 30));

      body = {'detail': [{'msg': 'field required'}]};
      error = await api.get('/x').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.message, 'field required');
      expect(error.retryAfter, const Duration(seconds: 12));
    });

    test('a non-JSON error still has a message', () {
      final error = ApiException.fromResponse(http.Response('<html>', 502));
      expect(error.isServer, isTrue);
      expect(error.message, 'Server error (502)');
    });
  });

  group('retries', () {
    test('a GET is tried again after a network error or a 503', () async {
      var calls = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        retryDelay: Duration.zero,
        client: MockClient((_) async {
          calls++;
          if (calls == 1) throw http.ClientException('offline');
          if (calls == 2) return http.Response('', 503);
          return json([1, 2], 200);
        }),
      );
      expect(await api.get('/list'), [1, 2]);
      expect(calls, 3);

      calls = 1;
      await expectLater(api.get('/list', retry: false), throwsA(isA<ApiException>()));
      expect(calls, 2);
    });

    test('a POST is not; no answer is a network ApiException', () async {
      var calls = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        retryDelay: Duration.zero,
        client: MockClient((_) async {
          calls++;
          throw http.ClientException('offline');
        }),
      );
      final error = await api.post('/x').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.isNetwork, isTrue);
      expect(calls, 1);
    });

    test('a request that takes too long times out', () async {
      final api = ApiClient(
        baseUrl: 'https://api.test',
        getAttempts: 1,
        timeout: const Duration(milliseconds: 10),
        client: MockClient((_) => Completer<http.Response>().future),
      );
      final error = await api.get('/slow').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.isNetwork, isTrue);
      expect(error.cause, isA<TimeoutException>());
    });
  });

  group('401', () {
    test('one refresh for many requests, then each is sent again with the new token', () async {
      var current = 'old';
      var refreshes = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        token: () => current,
        refresh: () async {
          refreshes++;
          await Future<void>.delayed(const Duration(milliseconds: 5));
          current = 'new';
          return true;
        },
        client: MockClient((request) async => request.headers['Authorization'] == 'Bearer new'
            ? json({'ok': true}, 200)
            : http.Response('', 401)),
      );
      final results = await Future.wait([
        api.get('/a'),
        api.get('/b', headers: {'Authorization': 'Bearer old'}),
        api.post('/c'),
      ]);
      expect(results, everyElement({'ok': true}));
      expect(refreshes, 1);
    });

    test('a 401 a refresh does not fix calls onUnauthorized', () async {
      http.Response? expired;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        token: () => 't',
        refresh: () async => false,
        onUnauthorized: (response) => expired = response,
        client: MockClient((_) async => json({'detail': 'Invalid or expired token'}, 401)),
      );
      final error = await api.get('/me').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.isUnauthorized, isTrue);
      expect(expired?.statusCode, 401);
    });

    test('a refresh that could not be tried does not end the session', () async {
      var expired = false;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        token: () => 't',
        refresh: () async => throw StateError('offline'),
        onUnauthorized: (_) => expired = true,
        client: MockClient((_) async => json({'detail': 'Invalid or expired token'}, 401)),
      );
      final error = await api.get('/me').then<ApiException?>((_) => null, onError: (Object e) => e as ApiException);
      expect(error!.isUnauthorized, isTrue);
      expect(expired, isFalse);
    });
  });

  group('403 app_check_failed', () {
    http.Response refused() =>
        json({'detail': 'This request did not come from the official app.', 'code': 'app_check_failed'}, 403);

    test('renews App Check once and sends the request again with the new header', () async {
      var appCheck = 'expired';
      var renewals = 0;
      final seen = <String?>[];
      final api = ApiClient(
        baseUrl: 'https://api.test',
        headers: () => {'X-Firebase-AppCheck': appCheck},
        renewAppCheck: () async {
          renewals++;
          appCheck = 'fresh';
          return true;
        },
        client: MockClient((request) async {
          seen.add(request.headers['X-Firebase-AppCheck']);
          return request.headers['X-Firebase-AppCheck'] == 'fresh' ? json({'job_ids': ['a']}, 200) : refused();
        }),
      );
      expect(await api.post('/lemmas/generate', body: {'concept_ids': [1]}), {'job_ids': ['a']});
      expect(seen, ['expired', 'fresh']);
      expect(renewals, 1);
    });

    test('still refused after the renewal: the 403 goes back, without a third try', () async {
      var calls = 0;
      var renewals = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        renewAppCheck: () async {
          renewals++;
          return true;
        },
        client: MockClient((_) async {
          calls++;
          return refused();
        }),
      );
      await expectLater(
        api.post('/lemmas/generate'),
        throwsA(isA<ApiException>().having((e) => e.code, 'code', 'app_check_failed')),
      );
      expect(calls, 2);
      expect(renewals, 1);
    });

    test('no new token: the request is not sent again', () async {
      var calls = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        renewAppCheck: () async => false,
        client: MockClient((_) async {
          calls++;
          return refused();
        }),
      );
      final response = await api.send('POST', '/lemmas/generate');
      expect(response.statusCode, 403);
      expect(calls, 1);
    });

    test('a renewal that throws leaves the 403 as it is', () async {
      final api = ApiClient(
        baseUrl: 'https://api.test',
        renewAppCheck: () async => throw StateError('no attestation'),
        client: MockClient((_) async => refused()),
      );
      expect((await api.send('POST', '/lemmas/generate')).statusCode, 403);
    });

    test('another 403 renews nothing', () async {
      var calls = 0;
      var renewals = 0;
      final api = ApiClient(
        baseUrl: 'https://api.test',
        renewAppCheck: () async {
          renewals++;
          return true;
        },
        client: MockClient((_) async {
          calls++;
          return json({'detail': 'Not yours', 'code': 'forbidden'}, 403);
        }),
      );
      expect((await api.send('GET', '/decks/1')).statusCode, 403);
      expect(calls, 1);
      expect(renewals, 0);
    });
  });

  test('multipart sends files and fields, refreshing on a 401', () async {
    var current = 'old';
    final seen = <String>[];
    final api = ApiClient(
      baseUrl: 'https://api.test',
      token: () => current,
      refresh: () async {
        current = 'new';
        return true;
      },
      client: MockClient((request) async {
        seen.add('${request.method} ${request.headers['Authorization']} ${request.headers['content-type']}');
        if (request.headers['Authorization'] != 'Bearer new') return http.Response('', 401);
        expect(utf8.decode(request.bodyBytes), contains('filename="a.jpg"'));
        return json({'url': '/a.jpg'}, 200);
      }),
    );
    final result = await api.multipart('/photo',
        method: 'PUT',
        files: [const ApiFile('file', [1, 2, 3], filename: 'a.jpg', contentType: 'image/jpeg')],
        fields: {'kind': 'avatar'});
    expect(result, {'url': '/a.jpg'});
    expect(seen, hasLength(2));
    expect(seen.last, startsWith('PUT Bearer new multipart/form-data'));
  });
}
