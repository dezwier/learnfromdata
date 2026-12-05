import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_errors/lfd_errors.dart';
import 'package:sentry_flutter/sentry_flutter.dart';

void main() {
  test('configure sends errors only', () {
    final options = SentryFlutterOptions();
    LfdErrors.configure(options,
        dsn: 'https://public@o1.ingest.de.sentry.io/1', release: 'x-app@1.0.0');
    expect(options.dsn, 'https://public@o1.ingest.de.sentry.io/1');
    expect(options.release, 'x-app@1.0.0');
    expect(options.sendDefaultPii, isFalse);
    expect(options.tracesSampleRate, 0);
    expect(options.enableAutoSessionTracking, isFalse);
    expect(options.attachScreenshot, isFalse);
  });

  testWidgets('debug build runs the app without Sentry', (tester) async {
    await LfdErrors.run(const Text('hi', textDirection: TextDirection.ltr),
        dsn: 'https://public@o1.ingest.de.sentry.io/1', release: 'x-app@1.0.0');
    await tester.pump();
    expect(find.text('hi'), findsOneWidget);
    expect(LfdErrors.isOn, isFalse);
    await LfdErrors.capture(StateError('ignored'));
  });
}
