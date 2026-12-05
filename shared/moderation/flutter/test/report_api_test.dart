import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_moderation/lfd_moderation.dart';

void main() {
  late List<String> calls;
  late Map<String, String> sentFields;
  Object? mineJson;

  ReportApi api() => ReportApi(
        get: (path, query) async {
          calls.add('GET $path ${query['target_type']}:${query['target_id']}');
          return mineJson;
        },
        getBytes: (path) async => <int>[],
        postMultipart: (path, fields, {file, fileName}) async {
          calls.add('POST $path ${fileName ?? '-'}');
          sentFields = fields;
        },
        delete: (path) async => calls.add('DELETE $path'),
      );

  setUp(() {
    calls = [];
    sentFields = {};
    mineJson = null;
  });

  test('parses my report and sends target fields', () async {
    mineJson = {
      'id': 4,
      'status': 'new',
      'reason_code': 'spam',
      'reason_text': null,
      'created_at': '2026-12-05T10:00:00',
      'has_screenshot': true,
    };
    final mine = await api().mine('card', 7);
    expect(mine!.isPending, isTrue);
    expect(mine.canCancel, isTrue);
    expect(mine.createdAt.toUtc(), DateTime.utc(2026, 12, 5, 10));

    await api().submit(
      targetType: 'card',
      targetId: 7,
      reasonCode: 'other',
      reasonText: '  ',
      extra: {'lemma_source_id': '3'},
      screenshot: [1, 2],
    );
    expect(sentFields, {
      'lemma_source_id': '3',
      'target_type': 'card',
      'target_id': '7',
      'reason_code': 'other',
    });
    await api().cancel(4);
    expect(calls, [
      'GET /content-reports/me card:7',
      'POST /content-reports screenshot.jpg',
      'DELETE /content-reports/me?report_id=4',
    ]);
  });

  testWidgets('sheet sends the report and returns the option', (tester) async {
    ReportResult? result;
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: Builder(
          builder: (context) => TextButton(
            onPressed: () async {
              result = await showReportSheet(
                context,
                api: api(),
                targetType: 'user',
                targetId: 9,
                option: 'Also block this user',
              );
            },
            child: const Text('open'),
          ),
        ),
      ),
    ));
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();
    expect(find.text('Report'), findsOneWidget);
    await tester.tap(find.text('Also block this user'));
    await tester.pump();
    await tester.ensureVisible(find.text('Submit report'));
    await tester.tap(find.text('Submit report'));
    await tester.pumpAndSettle();
    expect(result?.option, isTrue);
    expect(sentFields['target_id'], '9');
  });
}
