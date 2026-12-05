import 'package:flutter/material.dart';

import 'relationship.dart';
import 'social_api.dart';
import 'social_strings.dart';

/// The friend button and request bar on another user's profile.
///
/// [primary] does what the friend button means now: send a request, cancel
/// yours, remove a friend or lift your block (the last three after a confirm).
/// [accept] and [decline] answer their request. [onMessage] shows results (a
/// SnackBar by default); [onChanged] runs after every change, e.g. to refresh
/// notifications.
class RelationshipController extends ChangeNotifier {
  RelationshipController({
    required this.api,
    required this.userId,
    required this.userName,
    this.strings = const SocialStrings(),
    this.describeError,
    this.onMessage,
    this.onChanged,
    Relationship? initial,
  }) : _relationship = initial;

  final SocialApi api;
  final int userId;
  /// Shown in the confirm dialogs; set it later if the name loads after the controller.
  String userName;
  final SocialStrings strings;
  final String Function(Object error)? describeError;
  final void Function(BuildContext context, String message, bool isError)? onMessage;
  final void Function(Relationship relationship)? onChanged;

  Relationship? _relationship;
  bool _busy = false;
  bool _disposed = false;

  /// Null until [load] finishes.
  Relationship? get relationship => _relationship;
  bool get busy => _busy;

  /// The friend button applies (not yourself, not their pending request or block).
  bool get hasPrimary {
    final r = _relationship;
    return r != null && !r.isSelf && !r.isIncomingRequest && !r.isBlockedByThem;
  }

  IconData get icon {
    final r = _relationship;
    if (r == null || r.isNone || r.isSelf) return Icons.person_add_alt_1_outlined;
    if (r.isFriend) return Icons.person_remove_alt_1_outlined;
    if (r.isBlocked) return Icons.person_off_outlined;
    if (r.isOutgoingRequest) return Icons.hourglass_top_outlined;
    return Icons.person_add_alt_1_outlined;
  }

  /// Show Accept / Decline: they asked you. With [whileLoading], also before the state is known
  /// (when the profile was opened from a friend-request notification).
  bool showRequestBar({bool whileLoading = false}) {
    final r = _relationship;
    return r == null ? whileLoading : r.isIncomingRequest;
  }

  Future<void> load() async {
    try {
      _set(await api.fetch(userId), notify: false);
    } catch (_) {
      // The profile still shows; the button stays hidden.
    }
  }

  /// Set from outside, e.g. after the report sheet blocked the user.
  void set(Relationship relationship) => _set(relationship);

  void _set(Relationship relationship, {bool notify = true}) {
    _relationship = relationship;
    if (_disposed) return;
    notifyListeners();
    if (notify) onChanged?.call(relationship);
  }

  Future<void> primary(BuildContext context) async {
    final r = _relationship;
    if (r == null || _busy || !hasPrimary) return;
    if (r.isNone) {
      await _run(context, () => api.sendRequest(userId), strings.requestSent);
    } else if (r.isOutgoingRequest) {
      if (await _confirm(context, strings.cancelRequestTitle, strings.cancelRequestBody, strings.cancelRequestConfirm) &&
          context.mounted) {
        await _run(context, () => api.cancel(userId), strings.requestCancelled);
      }
    } else if (r.isFriend) {
      if (await _confirm(context, strings.removeFriendTitle, strings.removeFriendBody, strings.removeFriendConfirm) &&
          context.mounted) {
        await _run(context, () => api.removeFriend(userId), strings.friendRemoved);
      }
    } else if (r.isBlockedByMe) {
      if (await _confirm(context, strings.unblockTitle, strings.unblockBody, strings.unblockConfirm) &&
          context.mounted) {
        await _run(context, () => api.unblock(userId), strings.unblocked);
      }
    }
  }

  Future<bool> accept(BuildContext context) => _run(context, () => api.accept(userId), strings.requestAccepted);

  /// True when declined; the profile usually closes then.
  Future<bool> decline(BuildContext context) => _run(context, () => api.reject(userId), strings.requestDeclined);

  Future<bool> _run(BuildContext context, Future<Relationship> Function() call, String done) async {
    if (_busy) return false;
    _busy = true;
    notifyListeners();
    try {
      final next = await call();
      if (context.mounted) _say(context, done, false);
      _set(next);
      return true;
    } catch (e) {
      if (context.mounted) _say(context, describeError?.call(e) ?? strings.failed, true);
      return false;
    } finally {
      _busy = false;
      if (!_disposed) notifyListeners();
    }
  }

  void _say(BuildContext context, String message, bool isError) {
    if (onMessage != null) {
      onMessage!(context, message, isError);
    } else {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(message)));
    }
  }

  Future<bool> _confirm(BuildContext context, String title, String body, String confirm) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(title),
        content: Text(body.replaceAll('{name}', userName)),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: Text(strings.keep)),
          TextButton(onPressed: () => Navigator.pop(ctx, true), child: Text(confirm)),
        ],
      ),
    );
    return ok == true;
  }

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }
}

/// Decline / Accept for an incoming friend request. [onDeclined] usually closes the profile.
class FriendRequestBar extends StatelessWidget {
  const FriendRequestBar({super.key, required this.controller, this.onDeclined});

  final RelationshipController controller;
  final VoidCallback? onDeclined;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: controller,
      builder: (context, _) {
        final busy = controller.busy;
        return Row(
          children: [
            Expanded(
              child: OutlinedButton(
                onPressed: busy
                    ? null
                    : () async {
                        if (await controller.decline(context)) onDeclined?.call();
                      },
                child: Text(controller.strings.decline),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: FilledButton(
                onPressed: busy ? null : () => controller.accept(context),
                child: busy
                    ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2))
                    : Text(controller.strings.accept),
              ),
            ),
          ],
        );
      },
    );
  }
}
