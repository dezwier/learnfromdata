import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_notifications/inbox.dart';

class Note implements InboxEntry {
  const Note(this.id, this.type, this.at, {this.read = false});

  @override
  final int id;
  final String type;
  final DateTime at;
  @override
  final bool read;

  factory Note.fromJson(Map<String, dynamic> j) =>
      Note(j['id'] as int, j['type'] as String, DateTime.parse(j['at'] as String), read: j['read'] as bool);
  Map<String, dynamic> toJson() => {'id': id, 'type': type, 'at': at.toIso8601String(), 'read': read};
}

void main() {
  late List<String> calls;
  late List<Map<String, Object?>> server;
  late List<Note> tapped;

  InboxController<Note> inbox() => InboxController<Note>(
        api: InboxApi(
          get: (path) async => {'notifications': server},
          patch: (path) async => calls.add('PATCH $path'),
          post: (path) async => calls.add('POST $path'),
        ),
        parse: Note.fromJson,
        toJson: (n) => n.toJson(),
        withRead: (n) => Note(n.id, n.type, n.at, read: true),
      );

  InboxTile? tile(BuildContext context, Note n) => switch (n.type) {
        'friend' => InboxTile(icon: Icons.person_add, title: 'Friend ${n.id}', subtitle: 'Tap to review', time: n.at),
        'site' => InboxTile(icon: Icons.explore, title: 'Site ${n.id}', time: n.at),
        _ => null,
      };

  Future<void> pump(WidgetTester tester, InboxBell<Note> bell) async {
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(appBar: AppBar(actions: [bell])),
    ));
  }

  setUp(() {
    calls = [];
    tapped = [];
    server = [
      {'id': 1, 'type': 'friend', 'at': '2026-12-01T09:05:00', 'read': false},
      {'id': 2, 'type': 'site', 'at': '2026-12-02T10:30:00', 'read': false},
      {'id': 3, 'type': 'hidden', 'at': '2026-12-03T11:00:00', 'read': false},
      {'id': 4, 'type': 'friend', 'at': '2026-11-30T08:00:00', 'read': true},
    ];
  });

  testWidgets('count on the bell, cleared when the panel opens', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(tester, InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add));

    expect(find.text('3'), findsOneWidget);
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    expect(c.unreadCountForBadge, 0);
    expect(find.text('3'), findsNothing);
  });

  testWidgets('panel: rows the app describes, sorted, hidden types left out', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(
      tester,
      InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add, sort: (a, b) => b.at.compareTo(a.at)),
    );
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    expect(find.text('Mark all as read'), findsOneWidget);
    expect(find.text('Tap to review'), findsNWidgets(2));
    expect(find.text('09:05'), findsOneWidget);
    expect(find.textContaining('hidden'), findsNothing);
    final titles = tester.widgetList<ListTile>(find.byType(ListTile)).map((t) => (t.title as Text).data).toList();
    expect(titles, ['Site 2', 'Friend 1', 'Friend 4']);

    final unread = tester.widget<Text>(find.text('Friend 1'));
    final read = tester.widget<Text>(find.text('Friend 4'));
    expect(unread.style?.fontWeight, FontWeight.w600);
    expect(read.style?.fontWeight, FontWeight.normal);
  });

  testWidgets('tap marks read, closes the panel, then routes', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(tester, InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add));
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    await tester.tap(find.text('Friend 1'));
    await tester.pumpAndSettle();

    expect(calls, ['PATCH /notifications/1/read']);
    expect(tapped.map((n) => n.id), [1]);
    expect(find.text('Friend 1'), findsNothing);
  });

  testWidgets('markReadOnTap can leave an item unread', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(
      tester,
      InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add, markReadOnTap: (n) => n.type != 'site'),
    );
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    await tester.tap(find.text('Site 2'));
    await tester.pumpAndSettle();

    expect(calls, isEmpty);
    expect(tapped.map((n) => n.id), [2]);
  });

  testWidgets('mark all read, and a tap outside closes', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(tester, InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add));
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    await tester.tap(find.text('Mark all as read'));
    await tester.pumpAndSettle();
    expect(calls, ['POST /notifications/read-all']);
    expect(c.unreadCount, 0);
    expect(find.text('Mark all as read'), findsNothing);

    await tester.tapAt(const Offset(5, 500));
    await tester.pumpAndSettle();
    expect(find.text('Friend 1'), findsNothing);
    expect(tapped, isEmpty);
  });

  testWidgets('empty state, with the app labels', (tester) async {
    server = [];
    final c = inbox();
    await c.refreshInBackground();
    await pump(tester, InboxBell<Note>(inbox: c, tile: tile, onTap: tapped.add, emptyLabel: 'Nothing here'));
    await tester.tap(find.byIcon(Icons.notifications_outlined));
    await tester.pumpAndSettle();

    expect(find.text('Nothing here'), findsOneWidget);
    expect(find.byType(ListTile), findsNothing);
  });

  testWidgets('own button with the unread dot', (tester) async {
    final c = inbox();
    await c.refreshInBackground();
    await pump(
      tester,
      InboxBell<Note>(
        inbox: c,
        tile: tile,
        onTap: tapped.add,
        button: (context, unread) => SizedBox(
          width: 36,
          height: 36,
          child: Stack(children: [
            const Icon(Icons.notifications_none),
            if (unread > 0) const InboxUnreadDot(glow: true),
          ]),
        ),
      ),
    );
    expect(find.byType(InboxUnreadDot), findsOneWidget);

    await tester.tap(find.byIcon(Icons.notifications_none));
    await tester.pumpAndSettle();
    expect(find.byType(InboxUnreadDot), findsNothing);
    expect(find.text('Friend 1'), findsOneWidget);
  });
}
