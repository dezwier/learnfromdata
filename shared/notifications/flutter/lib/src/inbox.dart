import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';

/// What the inbox needs from the app's notification item.
abstract interface class InboxEntry {
  int get id;
  bool get read;
}

/// The `/notifications` endpoints over the app's HTTP client.
class InboxApi {
  const InboxApi({
    required this.get,
    required this.patch,
    required this.post,
    this.path = '/notifications',
  });

  /// Returns decoded JSON.
  final Future<Object?> Function(String path) get;
  final Future<void> Function(String path) patch;
  final Future<void> Function(String path) post;

  /// Including any API prefix the client does not add, e.g. `/api/v1/notifications`.
  final String path;

  Future<Map<String, dynamic>> fetch() async => Map<String, dynamic>.from(await get(path) as Map);

  Future<void> markRead(int id) => patch('$path/$id/read');

  Future<void> markAllRead() => post('$path/read-all');
}

/// Where the inbox keeps the last list per user, so it shows at once on the next launch.
class InboxCache {
  const InboxCache({required this.read, required this.write});

  final Future<String?> Function(int userId) read;
  final Future<void> Function(int userId, Map<String, Object?> json) write;
}

/// The signed-in user's notifications: list, unread counts, mark read.
///
/// Stale-while-revalidate: [hydrate] shows the cached list, [refreshInBackground]
/// fetches (concurrent calls share one request). Marking read is optimistic and
/// rolls back on failure, and failed marks are retried (and shown read) on the
/// next refresh. [onUnread] gets the unread count whenever it may have changed (the
/// app icon badge); [onResponse] gets the full list response (extra fields).
class InboxController<T extends InboxEntry> extends ChangeNotifier {
  InboxController({
    required this.api,
    required this.parse,
    required this.toJson,
    required this.withRead,
    this.keep,
    this.cache,
    this.onUnread,
    this.onResponse,
  });

  final InboxApi api;
  final T Function(Map<String, dynamic> json) parse;
  final Map<String, dynamic> Function(T item) toJson;

  /// A copy of the item marked read.
  final T Function(T item) withRead;

  /// Items to show; others are dropped (e.g. types the app shows elsewhere).
  final bool Function(T item)? keep;
  final InboxCache? cache;
  final void Function(int unread)? onUnread;
  final void Function(Map<String, dynamic> response)? onResponse;

  final List<T> _items = [];
  final Set<int> _seenForBadge = {};
  final Set<int> _pendingRead = {};
  int? _userId;
  bool _loading = false;
  bool _refreshing = false;
  bool _queued = false;
  Future<void>? _inFlight;

  List<T> get items => List.unmodifiable(_items);
  int get unreadCount => _items.where((e) => !e.read).length;
  bool get isLoading => _loading;
  bool get isRefreshingInBackground => _refreshing;

  /// For the bell: unread items not yet seen in the open panel.
  int get unreadCountForBadge => _items.where((e) => !e.read && !_seenForBadge.contains(e.id)).length;

  void _changed() {
    notifyListeners();
    onUnread?.call(unreadCount);
  }

  List<T> _parse(Object? list) => [
        for (final e in (list as List? ?? const []))
          parse(Map<String, dynamic>.from(e as Map)),
      ].where((e) => keep?.call(e) ?? true).toList();

  void _bind(int? userId) {
    if (userId == null) return;
    if (_userId != null && _userId != userId) {
      _items.clear();
      _seenForBadge.clear();
      _pendingRead.clear();
    }
    _userId = userId;
  }

  /// Show the cached list for [userId] (cold start, after sign-in).
  Future<void> hydrate(int? userId) async {
    if (userId == null) return;
    _bind(userId);
    final c = cache;
    if (c == null) return;
    try {
      final raw = await c.read(userId);
      if (raw == null) return;
      final json = jsonDecode(raw);
      if (json is! Map) return;
      _items
        ..clear()
        ..addAll(_parse(json['notifications']));
      final pending = json['pending_mark_read_ids'];
      if (pending is List) _pendingRead.addAll(pending.whereType<num>().map((n) => n.toInt()));
      _changed();
    } catch (e) {
      debugPrint('InboxController.hydrate: $e');
    }
  }

  /// The panel opened: the bell clears, items stay unread until tapped.
  void markCurrentAsSeenForBadge() {
    var changed = false;
    for (final e in _items) {
      if (_seenForBadge.add(e.id)) changed = true;
    }
    if (changed) notifyListeners();
  }

  Future<void> refreshInBackground({int? authenticatedUserId}) {
    _bind(authenticatedUserId);
    if (_inFlight != null) {
      _queued = true;
      return _inFlight!;
    }
    _refreshing = true;
    notifyListeners();
    _inFlight = _fetch().whenComplete(() {
      _inFlight = null;
      _refreshing = false;
      _changed();
      if (_queued) {
        _queued = false;
        unawaited(refreshInBackground());
      }
    });
    return _inFlight!;
  }

  /// Await a fresh list (pull to refresh).
  Future<void> refreshAndWait({int? authenticatedUserId}) async {
    _loading = true;
    notifyListeners();
    try {
      await refreshInBackground(authenticatedUserId: authenticatedUserId);
    } finally {
      _loading = false;
      notifyListeners();
    }
  }

  Future<void> _fetch() async {
    try {
      final json = await api.fetch();
      onResponse?.call(json);
      _items
        ..clear()
        ..addAll(_parse(json['notifications']));
      for (final id in _pendingRead.toList()) {
        final i = _items.indexWhere((e) => e.id == id);
        if (i >= 0 && !_items[i].read) _items[i] = withRead(_items[i]);
        unawaited(_sendRead(id));
      }
      await _persist();
    } catch (e) {
      debugPrint('InboxController.refresh: $e');
    }
  }

  Future<void> _persist() async {
    final c = cache;
    final uid = _userId;
    if (c == null || uid == null) return;
    try {
      await c.write(uid, {
        'notifications': _items.map(toJson).toList(),
        'pending_mark_read_ids': _pendingRead.toList(),
      });
    } catch (e) {
      debugPrint('InboxController.persist: $e');
    }
  }

  Future<bool> _sendRead(int id) async {
    try {
      await api.markRead(id);
      _pendingRead.remove(id);
      await _persist();
      return true;
    } catch (_) {
      return false;
    }
  }

  /// Mark one item read: at once on screen, then on the server. If that fails the
/// item shows unread again and the next refresh retries.
  Future<void> markRead(int id) async {
    if (id <= 0) return;
    final i = _items.indexWhere((e) => e.id == id);
    if (i < 0) {
      // Not loaded yet (e.g. opened from a push): mark it on the server anyway.
      _pendingRead.add(id);
      await _persist();
      await _sendRead(id);
      return;
    }
    if (_items[i].read) return;
    final before = _items[i];
    _items[i] = withRead(before);
    _pendingRead.add(id);
    _changed();
    await _persist();
    if (!await _sendRead(id)) {
      // Shown unread again; still pending, so the next refresh retries it.
      final j = _items.indexWhere((e) => e.id == id);
      if (j >= 0) _items[j] = before;
      _changed();
      await _persist();
    }
  }

  /// Mark everything read in one request; rolls back if it fails.
  Future<void> markAllRead() async {
    if (!_items.any((e) => !e.read)) return;
    final before = List<T>.of(_items);
    for (var i = 0; i < _items.length; i++) {
      if (!_items[i].read) _items[i] = withRead(_items[i]);
    }
    _changed();
    try {
      await api.markAllRead();
      _pendingRead.clear();
      await _persist();
    } catch (e) {
      _items
        ..clear()
        ..addAll(before);
      _changed();
    }
  }

  /// Signed out.
  void clear() {
    _items.clear();
    _seenForBadge.clear();
    _pendingRead.clear();
    _userId = null;
    _inFlight = null;
    _queued = false;
    _loading = false;
    _refreshing = false;
    _changed();
  }
}
