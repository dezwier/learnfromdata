import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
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
                  children: const [
                    SizedBox(height: 2000, child: Text('sheet'))
                  ],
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
      VoidCallback? onTap,
    }) =>
        _app(SizedBox(
          width: 300,
          child: TurnableCard(
            front: const SizedBox(height: 120, child: Text('front')),
            back: const SizedBox(height: 120, child: Text('back')),
            initialBackFaceVisible: initialBack,
            interactionEnabled: enabled,
            onBackFaceVisibleChanged: onBack,
            onTap: onTap,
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

    testWidgets('with onTap, a tap is the app\'s and a drag still turns it',
        (tester) async {
      var taps = 0;
      await tester.pumpWidget(card(onTap: () => taps++));
      await tester.tap(find.byType(TurnableCard));
      await tester.pumpAndSettle();
      expect(taps, 1);
      expect(frontShown(tester), isTrue);
      await tester.drag(find.byType(TurnableCard), const Offset(-120, 0));
      await tester.pumpAndSettle();
      expect(find.text('back').hitTestable(), findsOneWidget);
      expect(taps, 1);
    });

    testWidgets('mid-turn it is lifted off its scroll view, unless told to stay',
        (tester) async {
      Future<bool> inViewportMidTurn(bool lift) async {
        await tester.pumpWidget(MaterialApp(
          home: Scaffold(
            body: ListView(
              children: [
                TurnableCard(
                  key: ValueKey<bool>(lift),
                  fixedFaceHeight: 200,
                  liftWhileTurning: lift,
                  front: const Center(child: Text('lift-front')),
                  back: const Center(child: Text('lift-back')),
                ),
              ],
            ),
          ),
        ));
        final gesture =
            await tester.startGesture(tester.getCenter(find.byType(TurnableCard)));
        for (var i = 0; i < 4; i++) {
          await gesture.moveBy(const Offset(-10, 0));
          await tester.pump(const Duration(milliseconds: 16));
        }
        for (var i = 0; i < 3; i++) {
          await tester.pump(const Duration(milliseconds: 16));
        }
        RenderObject? node = tester.renderObject(find.text('lift-front'));
        var inViewport = false;
        while (node != null) {
          if (node is RenderViewport) inViewport = true;
          node = node.parent;
        }
        await gesture.up();
        await tester.pumpAndSettle();
        return inViewport;
      }

      expect(await inViewportMidTurn(true), isFalse);
      expect(await inViewportMidTurn(false), isTrue);
    });

    testWidgets('with sharesDrag, one drag turns every card it passes over',
        (tester) async {
      Future<Set<int>> turnedByOneDrag(bool shares) async {
        final turned = <int>{};
        await tester.pumpWidget(MaterialApp(
          home: Scaffold(
            body: Row(
              children: [
                for (var i = 0; i < 3; i++)
                  SizedBox(
                    width: 100,
                    child: TurnableCard(
                      key: ValueKey('$shares-$i'),
                      fixedFaceHeight: 100,
                      sharesDrag: shares,
                      onBackFaceVisibleChanged: (_) => turned.add(i),
                      front: const SizedBox.expand(),
                      back: const SizedBox.expand(),
                    ),
                  ),
              ],
            ),
          ),
        ));
        final gesture = await tester.startGesture(const Offset(30, 50));
        for (var i = 0; i < 25; i++) {
          await gesture.moveBy(const Offset(10, 0));
          await tester.pump(const Duration(milliseconds: 16));
        }
        await gesture.up();
        await tester.pumpAndSettle();
        return turned;
      }

      expect(await turnedByOneDrag(true), {0, 1, 2});
      expect(await turnedByOneDrag(false), {0});
    });

    testWidgets('draws the face overlay over each face', (tester) async {
      await tester.pumpWidget(card());
      expect(find.byKey(const Key('gloss')), findsWidgets);
    });
  });
  group('CardSlab', () {
    Widget slab(double angle, {double thickness = 6}) => _app(Center(
          child: SizedBox(
            width: 200,
            height: 120,
            child: CardSlab(
              angle: angle,
              thickness: thickness,
              borderRadius: 16,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(16),
                boxShadow: const [BoxShadow(blurRadius: 8)],
              ),
              child: const Text('face'),
            ),
          ),
        ));

    Rect faceRect(WidgetTester tester) => tester.getRect(find.text('face'));

    testWidgets('at rest it lies where a flat card would', (tester) async {
      await tester.pumpWidget(slab(0, thickness: 0));
      final flat = faceRect(tester);
      await tester.pumpWidget(slab(0));
      expect(faceRect(tester), flat);
      expect(tester.getSize(find.byType(CardSlab)), const Size(200, 120));
    });

    testWidgets('the edge is drawn behind the face, the shadow on the back',
        (tester) async {
      await tester.pumpWidget(slab(0.6));
      final boxes = tester
          .widgetList<DecoratedBox>(find.descendant(
            of: find.byType(CardSlab),
            matching: find.byType(DecoratedBox),
          ))
          .map((b) => b.decoration as BoxDecoration)
          .toList();
      expect(boxes.length, greaterThan(2));
      expect(boxes.first.boxShadow, isNotEmpty);
      expect(boxes.skip(1).every((d) => d.boxShadow == null), isTrue);
    });

    testWidgets('a thickness of 0 is one flat card', (tester) async {
      await tester.pumpWidget(slab(0.6, thickness: 0));
      expect(
        find.descendant(
          of: find.byType(CardSlab),
          matching: find.byType(DecoratedBox),
        ),
        findsOneWidget,
      );
    });

    test('knows which side faces the viewer', () {
      expect(CardSlab.backVisible(0), isFalse);
      expect(CardSlab.backVisible(math.pi), isTrue);
      expect(CardSlab.backVisible(-math.pi), isTrue);
      expect(CardSlab.backVisible(2 * math.pi + 0.1), isFalse);
    });
  });
}
