/// How the signed-in user stands with another user (`GET /user-relationships/{id}`).
class Relationship {
  const Relationship({
    required this.targetUserId,
    this.type = 'none',
    this.actionUserId,
  });

  final int targetUserId;

  /// `none`, `self`, `friend_pending`, `friend` or `blocked`.
  final String type;

  /// Who sent the request, accepted it, or owns the block.
  final int? actionUserId;

  factory Relationship.fromJson(Map<String, dynamic> json) => Relationship(
        targetUserId: (json['target_user_id'] as num?)?.toInt() ?? 0,
        type: json['relationship_type'] as String? ?? 'none',
        actionUserId: (json['action_user_id'] as num?)?.toInt(),
      );

  bool get isNone => type == 'none';
  bool get isSelf => type == 'self';
  bool get isFriend => type == 'friend';
  bool get isBlocked => type == 'blocked';

  /// The other user acted: they sent the request or own the block.
  bool get _byThem => actionUserId == targetUserId;

  bool get isOutgoingRequest => type == 'friend_pending' && !_byThem;
  bool get isIncomingRequest => type == 'friend_pending' && _byThem;
  bool get isBlockedByMe => isBlocked && !_byThem;
  bool get isBlockedByThem => isBlocked && _byThem;
}
