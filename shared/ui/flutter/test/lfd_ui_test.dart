import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_ui/lfd_ui.dart';

Widget _app(Widget child, {ThemeData? theme}) => MaterialApp(
      theme: theme,
      home: Scaffold(body: Center(child: child)),
    );

Color _pulseColor(WidgetTester tester) {
  final box = tester.widget<DecoratedBox>(
    find.descendant(
      of: find.byType(PulsePlaceholder),
      matching: find.byType(DecoratedBox),
    ),
  );
  return (box.decoration as BoxDecoration).color!;
}

void main() {
  group('PulsePlaceholder', () {
    testWidgets('takes its colours from PulseTheme, map apart from image',
        (tester) async {
      const image = Color(0xFF112233);
      const map = Color(0xFF445566);
      final theme = ThemeData(extensions: const [
        PulseTheme(
          color: image,
          highlight: image,
          mapColor: map,
          mapHighlight: map,
        ),
      ]);
      await tester.pumpWidget(_app(
        const SizedBox(width: 40, height: 40, child: PulsePlaceholder.image()),
        theme: theme,
      ));
      expect(_pulseColor(tester), image);
      await tester.pumpWidget(_app(
        const SizedBox(width: 40, height: 40, child: PulsePlaceholder.map()),
        theme: theme,
      ));
      expect(_pulseColor(tester), map);
    });

    testWidgets('without a PulseTheme, the colour scheme', (tester) async {
      final theme = ThemeData();
      await tester.pumpWidget(_app(
        const SizedBox(width: 40, height: 40, child: PulsePlaceholder()),
        theme: theme,
      ));
      expect(_pulseColor(tester), theme.colorScheme.surfaceContainerHighest);
    });
  });

  group('DraggableSheetWrapper', () {
    testWidgets('dragged down to its minimum, the sheet closes',
        (tester) async {
      await tester.pumpWidget(MaterialApp(
        home: Builder(
          builder: (context) => TextButton(
            onPressed: () => showModalBottomSheet<void>(
              context: context,
              isScrollControlled: true,
              builder: (_) => DraggableSheetWrapper(
                childBuilder: (controller) => ListView(
                  controller: controller,
                  children: const [SizedBox(height: 2000, child: Text('sheet'))],
                ),
              ),
            ),
            child: const Text('open'),
          ),
        ),
      ));
      await tester.tap(find.text('open'));
      await tester.pumpAndSettle();
      expect(find.text('sheet'), findsOneWidget);
      await tester.timedDragFrom(
        const Offset(400, 100),
        const Offset(0, 500),
        const Duration(milliseconds: 300),
      );
      await tester.pumpAndSettle();
      expect(find.text('sheet'), findsNothing);
    });
  });

  group('TurnableCard', () {
    Widget card({
      bool initialBack = false,
      bool enabled = true,
      ValueChanged<bool>? onBack,
    }) =>
        _app(SizedBox(
          width: 300,
          child: TurnableCard(
            front: const SizedBox(height: 120, child: Text('front')),
            back: const SizedBox(height: 120, child: Text('back')),
            initialBackFaceVisible: initialBack,
            interactionEnabled: enabled,
            onBackFaceVisibleChanged: onBack,
            faceOverlay: (_, __) => const SizedBox.shrink(key: Key('gloss')),
          ),
        ));

    bool frontShown(WidgetTester tester) =>
        find.text('front').hitTestable().evaluate().isNotEmpty;

    testWidgets('a tap turns it to the back and reports it', (tester) async {
      final seen = <bool>[];
      await tester.pumpWidget(card(onBack: seen.add));
      expect(frontShown(tester), isTrue);
      await tester.tap(find.byType(TurnableCard));
      await tester.pumpAndSettle();
      expect(find.text('back').hitTestable(), findsOneWidget);
      expect(seen, [true]);
    });

    testWidgets('can start on the back, and ignore taps', (tester) async {
      await tester.pumpWidget(card(initialBack: true, enabled: false));
      expect(find.text('back').hitTestable(), findsOneWidget);
      await tester.tap(find.byType(TurnableCard));
      await tester.pumpAndSettle();
      expect(find.text('back').hitTestable(), findsOneWidget);
    });

    testWidgets('draws the face overlay over each face', (tester) async {
      await tester.pumpWidget(card());
      expect(find.byKey(const Key('gloss')), findsWidgets);
    });
  });
}
