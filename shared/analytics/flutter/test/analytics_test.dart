import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_analytics/lfd_analytics.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late List<Map<String, dynamic>> sent;
  late bool fail;
  late DateTime now;

  Future<LfdAnalytics> started({int batchSize = 20}) async {
    SharedPreferences.setMockInitialValues({});
    final a = LfdAnalytics(
      enabled: true,
      appVersion: '1.0.0+1',
      batchSize: batchSize,
      now: () => now,
      send: (body) async {
        if (fail) throw Exception('offline');
        sent.add(body);
      },
    );
    await a.start();
    addTearDown(a.dispose);
    return a;
  }

  setUp(() {
    sent = [];
    fail = false;
    now = DateTime.utc(2026, 12, 9, 10);
  });

  test('start records app_open with a stable install id', () async {
    final a = await started();
    expect(a.installId, hasLength(32));
    await a.flush();
    expect(sent.single['events'].single['name'], 'app_open');
    expect(sent.single['install_id'], a.installId);
    expect(sent.single['app_version'], '1.0.0+1');
  });

  test('a failed send keeps the events for the next try', () async {
    final a = await started();
    a.track('lesson_done', {'level': 3});
    fail = true;
    await a.flush();
    expect(a.queued, 2);
    fail = false;
    await a.flush();
    expect(a.queued, 0);
    expect(sent.single['events'].map((e) => e['name']), ['app_open', 'lesson_done']);
    expect(sent.single['events'].last['props'], {'level': 3});
  });

  test('sends in batches', () async {
    final a = await started(batchSize: 2);
    a.track('a');
    a.track('b');
    a.track('c');
    await a.flush();
    expect(sent.map((b) => (b['events'] as List).length), [2, 2]);
  });

  test('app_open again only after a long time away', () async {
    final a = await started();
    a.didChangeAppLifecycleState(AppLifecycleState.paused);
    now = now.add(const Duration(minutes: 5));
    a.didChangeAppLifecycleState(AppLifecycleState.resumed);
    a.didChangeAppLifecycleState(AppLifecycleState.paused);
    now = now.add(const Duration(hours: 1));
    a.didChangeAppLifecycleState(AppLifecycleState.resumed);
    await a.flush();
    final names = sent.expand((b) => b['events'] as List).map((e) => e['name']).toList();
    expect(names, ['app_open', 'app_open']);
  });

  test('off: records and sends nothing', () async {
    final a = LfdAnalytics(enabled: false, send: (body) async => sent.add(body));
    await a.start();
    a.track('lesson_done');
    await a.flush();
    expect(sent, isEmpty);
  });
}
