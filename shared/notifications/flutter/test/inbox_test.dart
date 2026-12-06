import 'dart:convert' as dc;

import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_notifications/lfd_notifications.dart';

class Note implements InboxEntry {
  const Note(this.id, this.type, {this.read = false});

  @override
  final int id;
  final String type;
  @override
  final bool read;

  factory Note.fromJson(Map<String, dynamic> j) => Note(j['id'] as int, j['type'] as String, read: j['read'] as bool);
  Map<String, dynamic> toJson() => {'id': id, 'type': type, 'read': read};
}

void main() {
  late List<String> calls;
  late List<Map<String, Object?>> server;
  var failRead = false;
  final badges = <int>[];
  String? cached;

  InboxController<Note> inbox() => InboxController<Note>(
        api: InboxApi(
          get: (path) async => {
            'notifications': server,
            'cards_due_count': 2,
          },
          patch: (path) async {
            calls.add('PATCH $path');
            if (failRead) throw Exception('offline');
          },
          post: (path) async => calls.add('POST $path'),
        ),
        parse: Note.fromJson,
        toJson: (n) => n.toJson(),
        withRead: (n) => Note(n.id, n.type, read: true),
        keep: (n) => n.type != 'cards_due',
        cache: InboxCache(read: (_) async => cached, write: (_, json) async => cached = _encode(json)),
        onUnread: badges.add,
      );

  setUp(() {
    calls = [];
    badges.clear();
    cached = null;
    failRead = false;
    server = [
      {'id': 1, 'type': 'friend_request_received', 'read': false},
      {'id': 2, 'type': 'cards_due', 'read': false},
      {'id': 3, 'type': 'topic_shared', 'read': true},
    ];
  });

  test('refresh, badge, mark read and retry', () async {
    final c = inbox();
    await c.refreshInBackground(authenticatedUserId: 7);
    expect(c.items.map((n) => n.id), [1, 3]);
    expect(c.unreadCount, 1);
    expect(badges.last, 1);
    c.markCurrentAsSeenForBadge();
    expect(c.unreadCountForBadge, 0);

    failRead = true;
    await c.markRead(1);
    expect(c.items.first.read, isFalse);
    expect(badges.last, 1);

    failRead = false;
    final again = inbox();
    await again.hydrate(7);
    await again.refreshInBackground();
    expect(again.items.first.read, isTrue);
    await Future<void>.delayed(Duration.zero);
    expect(calls, ['PATCH /notifications/1/read', 'PATCH /notifications/1/read']);
  });

  test('mark all read is one request', () async {
    final c = inbox();
    await c.refreshInBackground(authenticatedUserId: 7);
    await c.markAllRead();
    expect(c.unreadCount, 0);
    expect(calls, ['POST /notifications/read-all']);
  });
}

String _encode(Map<String, Object?> json) => dc.jsonEncode(json);
