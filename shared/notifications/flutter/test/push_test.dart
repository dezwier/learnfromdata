import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_notifications/lfd_notifications.dart';

void main() {
  test('onOpen gives the launch message first, then later taps', () async {
    final later = StreamController<PushData>();
    final got = <PushData>[];
    final sub = LfdPush.openStream(
      initial: Future.value({'type': 'cards_due'}),
      later: later.stream,
    ).listen(got.add);
    await Future<void>.delayed(Duration.zero);
    later.add({'type': 'trophy_awarded'});
    await Future<void>.delayed(Duration.zero);
    expect(got.map((d) => d['type']), ['cards_due', 'trophy_awarded']);
    await sub.cancel();
    await later.close();
  });

  test('no launch message: only later taps', () async {
    final got = await LfdPush.openStream(
      initial: Future.value(null),
      later: Stream.fromIterable([
        {'type': 'x'},
      ]),
    ).toList();
    expect(got, [
      {'type': 'x'},
    ]);
  });

  test('the same token is posted once while in flight, errors are swallowed', () async {
    var calls = 0;
    final gate = Completer<void>();
    Future<void> post(String token, String platform) async {
      calls++;
      await gate.future;
      throw Exception('offline');
    }

    final a = LfdPush.debugPost(post, 't');
    final b = LfdPush.debugPost(post, 't');
    gate.complete();
    await Future.wait([a, b]);
    expect(calls, 1);
  });
}
