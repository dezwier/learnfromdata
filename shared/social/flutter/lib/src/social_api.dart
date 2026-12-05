import 'relationship.dart';

/// The `/user-relationships` endpoints over the app's HTTP client.
class SocialApi {
  const SocialApi({
    required this.get,
    required this.post,
    this.path = '/user-relationships',
  });

  /// Returns decoded JSON.
  final Future<Object?> Function(String path, Map<String, String> query) get;
  final Future<Object?> Function(String path, Map<String, Object?>? body) post;

  /// Including any API prefix the client does not add, e.g. `/api/v1/user-relationships`.
  final String path;

  Relationship _rel(Object? json) => Relationship.fromJson(Map<String, dynamic>.from(json as Map));

  Future<Relationship> fetch(int userId) async => _rel(await get('$path/$userId', const {}));

  Future<Relationship> sendRequest(int userId) async =>
      _rel(await post('$path/friend-request', {'target_user_id': userId}));

  Future<Relationship> accept(int userId) async => _rel(await post('$path/friend-request/$userId/accept', null));

  Future<Relationship> reject(int userId) async => _rel(await post('$path/friend-request/$userId/reject', null));

  Future<Relationship> cancel(int userId) async => _rel(await post('$path/friend-request/$userId/cancel', null));

  Future<Relationship> removeFriend(int userId) async => _rel(await post('$path/friend/$userId/remove', null));

  Future<Relationship> block(int userId) async => _rel(await post('$path/block', {'target_user_id': userId}));

  Future<Relationship> unblock(int userId) async => _rel(await post('$path/unblock', {'target_user_id': userId}));

  Future<Set<int>> friendIds() async =>
      ((await get('$path/friends/me', const {})) as List).map((e) => (e as num).toInt()).toSet();

  /// One page of friends by username: the raw `user` maps (parse them with the
  /// app's user model) and the total.
  Future<({List<Map<String, dynamic>> users, int total})> friends({int offset = 0, int limit = 20}) async {
    final json = Map<String, dynamic>.from(
      await get('$path/friends/me/list', {'offset': '$offset', 'limit': '$limit'}) as Map,
    );
    final users = [
      for (final entry in (json['entries'] as List? ?? const []))
        Map<String, dynamic>.from((entry as Map)['user'] as Map),
    ];
    return (users: users, total: (json['total'] as num?)?.toInt() ?? users.length);
  }
}
