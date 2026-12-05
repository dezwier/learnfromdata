import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_social/lfd_social.dart';

Map<String, Object?> rel(String type, [int? action]) =>
    {'target_user_id': 2, 'relationship_type': type, 'action_user_id': action};

void main() {
  test('reads direction from the acting user', () {
    final outgoing = Relationship.fromJson(rel('friend_pending', 1));
    expect(outgoing.isOutgoingRequest, isTrue);
    expect(outgoing.isIncomingRequest, isFalse);
    expect(Relationship.fromJson(rel('friend_pending', 2)).isIncomingRequest, isTrue);
    expect(Relationship.fromJson(rel('blocked', 2)).isBlockedByThem, isTrue);
    expect(Relationship.fromJson(rel('blocked', 1)).isBlockedByMe, isTrue);
  });

  testWidgets('friend button sends, confirms removal, and the bar accepts', (tester) async {
    final calls = <String>[];
    var state = rel('none');
    final api = SocialApi(
      get: (path, query) async => state,
      post: (path, body) async {
        calls.add(path);
        if (path.endsWith('/friend-request')) state = rel('friend_pending', 1);
        if (path.endsWith('/accept')) state = rel('friend', 1);
        if (path.endsWith('/remove')) state = rel('none');
        return state;
      },
    );
    final controller = RelationshipController(api: api, userId: 2, userName: '@ann');
    await controller.load();
    expect(controller.hasPrimary, isTrue);

    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: Builder(
          builder: (context) => Column(children: [
            TextButton(onPressed: () => controller.primary(context), child: const Text('friend')),
            FriendRequestBar(controller: controller),
          ]),
        ),
      ),
    ));
    await tester.tap(find.text('friend'));
    await tester.pumpAndSettle();
    expect(controller.relationship!.isOutgoingRequest, isTrue);
    expect(controller.icon, Icons.hourglass_top_outlined);

    await tester.tap(find.text('Accept'));
    await tester.pumpAndSettle();
    expect(controller.relationship!.isFriend, isTrue);

    await tester.tap(find.text('friend'));
    await tester.pumpAndSettle();
    expect(find.text('Remove @ann from your friends?'), findsOneWidget);
    await tester.tap(find.text('Remove'));
    await tester.pumpAndSettle();
    expect(controller.relationship!.isNone, isTrue);
    expect(calls, [
      '/user-relationships/friend-request',
      '/user-relationships/friend-request/2/accept',
      '/user-relationships/friend/2/remove',
    ]);
  });
}
