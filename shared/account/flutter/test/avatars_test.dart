import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_account/lfd_account.dart';

void main() {
  test('24 ids, a01 to a24', () {
    expect(Avatars.ids.length, 24);
    expect(Avatars.ids.first, 'a01');
    expect(Avatars.ids.last, 'a24');
  });

  test('the fallback matches the API (lfd_account.avatars)', () {
    // Same values as python/tests/test_avatars.py.
    expect(Avatars.fallbackFor(1), 'a05');
    expect(Avatars.fallbackFor(42), 'a12');
    expect(Avatars.fallbackFor('rex'), 'a09');
    expect(Avatars.resolve('a09', seed: 1), 'a09');
    expect(Avatars.resolve('nope', seed: 1), 'a05');
    expect(Avatars.resolve(null, seed: 1), 'a05');
  });

  testWidgets('every avatar paints', (tester) async {
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(body: SingleChildScrollView(child: AvatarPicker(selected: 'a01', onSelected: (_) {}))),
    ));
    expect(find.byType(LfdAvatar), findsNWidgets(24));
    expect(tester.takeException(), isNull);
  });
}
