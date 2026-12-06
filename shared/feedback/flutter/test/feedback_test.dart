import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:lfd_feedback/lfd_feedback.dart';

void main() {
  testWidgets('validates, sends with the app name and closes', (tester) async {
    Map<String, dynamic>? sent;
    final client = MockClient((request) async {
      sent = jsonDecode(request.body) as Map<String, dynamic>;
      return http.Response('{"ok": true}', 200);
    });
    bool? result;
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: Builder(
          builder: (context) => TextButton(
            onPressed: () async => result = await showFeedbackSheet(
              context,
              source: 'talivo',
              email: 'ann@example.com',
              appVersion: '1.2.3',
              client: client,
            ),
            child: const Text('open'),
          ),
        ),
      ),
    ));
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Send'));
    await tester.pump();
    expect(find.text('Write a message first.'), findsOneWidget);

    await tester.enterText(find.byType(TextField).last, 'More dinosaurs please');
    await tester.tap(find.text('Send'));
    await tester.pumpAndSettle();
    expect(result, isTrue);
    expect(sent!['source'], 'talivo');
    expect(sent!['email'], 'ann@example.com');
    expect(sent!['message'], 'More dinosaurs please');
    expect(sent!['app_version'], '1.2.3');
  });

  test('a refused message throws with its status', () async {
    final client = MockClient((_) async => http.Response('', 429));
    expect(
      () => sendFeedback(source: 'x', email: 'a@b.co', message: 'hi', client: client),
      throwsA(isA<FeedbackException>().having((e) => e.status, 'status', 429)),
    );
  });
}
