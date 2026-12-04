import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_app_update/lfd_app_update.dart';

AppUpdate _update(Future<Object?> Function() fetch,
        {String installed = '1.4.0'}) =>
    AppUpdate(
      fetchPolicy: fetch,
      installedVersion: () async => installed,
      packageName: () async => 'com.example.app',
    );

void main() {
  test('versions compare number by number', () {
    expect(isOlderThan('1.3.9', '1.4.0'), isTrue);
    expect(isOlderThan('1.4', '1.4.0'), isFalse);
    expect(isOlderThan('1.4.0+45', '1.4.0'), isFalse);
    expect(isOlderThan('1.10.0', '1.9.0'), isFalse);
    expect(isOlderThan('1.4.0', '1.4.1'), isTrue);
    expect(isOlderThan('2.0.0', '1.99.0'), isFalse);
  });

  test('an empty or zero minimum blocks nothing', () {
    expect(isOlderThan('1.0.0', ''), isFalse);
    expect(isOlderThan('1.0.0', '0.0.0'), isFalse);
  });

  test('an older build is blocked', () async {
    final update = _update(() async => {'min_app_version': '1.5.0'});
    await update.check();
    expect(update.required, isTrue);
  });

  test('a current build is not blocked', () async {
    final update = _update(() async => {'min_app_version': '1.4.0'});
    await update.check();
    expect(update.required, isFalse);
  });

  test('failures block nothing and keep the last answer', () async {
    final answer = <String, Object?>{'min_app_version': '9.0.0'};
    var fail = false;
    final update = _update(() async {
      if (fail) throw Exception('offline');
      return answer;
    });
    await update.check();
    expect(update.required, isTrue);
    fail = true;
    await update.check();
    expect(update.required, isTrue);

    final fresh = _update(() async => throw Exception('offline'));
    await fresh.check();
    expect(fresh.required, isFalse);
  });

  test('lowering the minimum unblocks', () async {
    var minimum = '9.0.0';
    final update = _update(() async => {'min_app_version': minimum});
    await update.check();
    minimum = '1.0.0';
    await update.check();
    expect(update.required, isFalse);
  });

  testWidgets('the gate covers the app while an update is required',
      (tester) async {
    final update = _update(() async => {'min_app_version': '2.0.0'});
    await tester.pumpWidget(MaterialApp(
      builder: (context, child) => AppUpdateGate(
          update: update, title: 'Bitte aktualisieren', child: child!),
      home: const Text('home'),
    ));
    expect(find.text('home'), findsOneWidget);
    await tester.runAsync(update.check);
    await tester.pump();
    expect(find.text('home'), findsNothing);
    expect(find.text('Bitte aktualisieren'), findsOneWidget);
    expect(find.text('Update'), findsOneWidget);
  });
}
