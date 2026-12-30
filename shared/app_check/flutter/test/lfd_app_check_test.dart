import 'dart:async';
import 'dart:ui';

import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_app_check/lfd_app_check.dart';

void main() {
  setUp(LfdAppCheck.reset);
  tearDown(LfdAppCheck.reset);

  test('no header before there is a token', () {
    LfdAppCheck.token = null;
    expect(appCheckHeaders(), isEmpty);
    LfdAppCheck.token = '';
    expect(appCheckHeaders(), isEmpty);
  });

  test('the token goes in X-Firebase-AppCheck', () {
    LfdAppCheck.token = 'abc';
    expect(appCheckHeaders(), {'X-Firebase-AppCheck': 'abc'});
  });

  group('renew (the API refused the token)', () {
    test('forces a new token, which the next request carries', () async {
      LfdAppCheck.token = 'expired';
      final forced = <bool>[];
      LfdAppCheck.fetchToken = (force) async {
        forced.add(force);
        return 'fresh';
      };
      expect(await LfdAppCheck.renew(), isTrue);
      expect(forced, [true]);
      expect(appCheckHeaders(), {'X-Firebase-AppCheck': 'fresh'});
    });

    test('is false when the same token, or none, comes back', () async {
      LfdAppCheck.token = 'expired';
      LfdAppCheck.fetchToken = (_) async => 'expired';
      expect(await LfdAppCheck.renew(), isFalse);

      LfdAppCheck.reset();
      LfdAppCheck.token = 'expired';
      LfdAppCheck.fetchToken = (_) async => null;
      expect(await LfdAppCheck.renew(), isFalse);
      expect(LfdAppCheck.token, 'expired');
    });

    test('is false when the device cannot attest', () async {
      LfdAppCheck.token = 'expired';
      LfdAppCheck.fetchToken = (_) async => throw StateError('attestation failed');
      expect(await LfdAppCheck.renew(), isFalse);
    });

    test('requests refused together share one renewal', () async {
      LfdAppCheck.token = 'expired';
      var calls = 0;
      final answer = Completer<String?>();
      LfdAppCheck.fetchToken = (_) {
        calls++;
        return answer.future;
      };
      final both = Future.wait([LfdAppCheck.renew(), LfdAppCheck.renew()]);
      answer.complete('fresh');
      expect(await both, [isTrue, isTrue]);
      expect(calls, 1);
    });

    test('a request refused just after a renewal gets its answer, without another one', () async {
      LfdAppCheck.token = 'expired';
      var calls = 0;
      LfdAppCheck.fetchToken = (_) async {
        calls++;
        return 'fresh';
      };
      expect(await LfdAppCheck.renew(), isTrue);
      expect(await LfdAppCheck.renew(), isTrue);
      expect(calls, 1);
    });
  });

  testWidgets('back in the foreground, the app asks for a token (a new one when the old expired)',
      (tester) async {
    LfdAppCheck.token = 'expired';
    final forced = <bool>[];
    LfdAppCheck.fetchToken = (force) async {
      forced.add(force);
      return 'fresh';
    };
    LfdAppCheck.watchResume();
    for (final state in const [
      AppLifecycleState.inactive,
      AppLifecycleState.hidden,
      AppLifecycleState.paused,
      AppLifecycleState.hidden,
      AppLifecycleState.inactive,
      AppLifecycleState.resumed,
    ]) {
      tester.binding.handleAppLifecycleStateChanged(state);
    }
    await tester.pump();
    expect(forced, [false]); // not forced: the SDK answers with its own while that is valid
    expect(LfdAppCheck.token, 'fresh');
  });
}
