import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

/// The app session on the device: the app's own JWT and the signed-in user
/// (as the API sent it), in shared preferences (../../SPEC.md, Session).
///
/// The token is also kept in memory, so `ApiClient(token: store.token)` reads
/// it without going to disk on every request.
class SessionStore {
  SessionStore({this.tokenKey = 'auth_token', this.userKey = 'current_user'});

  /// Where the token is stored; `auth_token` in every app so far.
  final String tokenKey;

  /// Where the user's JSON is stored (Talivo `current_user`, Mesozoica `user_data`).
  final String userKey;

  String? _token;
  bool _loaded = false;

  /// The token in memory, without reading storage (null until [token] or a save).
  String? get cachedToken => _token;

  /// The token, or null when signed out. Reads storage once, then memory.
  Future<String?> token() async {
    if (_loaded) return _token;
    return reload();
  }

  /// Reads the token from storage again (at start-up, in tests).
  Future<String?> reload() async {
    final prefs = await SharedPreferences.getInstance();
    _token = prefs.getString(tokenKey);
    _loaded = true;
    return _token;
  }

  Future<bool> hasToken() async => (await token())?.isNotEmpty ?? false;

  Future<void> saveToken(String token) async {
    _token = token;
    _loaded = true;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(tokenKey, token);
  }

  /// Forgets the token and keeps the user (requests stop being signed).
  Future<void> clearToken() async {
    _token = null;
    _loaded = true;
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(tokenKey);
  }

  /// The stored user, only while there is a token; a user left without one is dropped.
  Future<Map<String, dynamic>?> user() async {
    final prefs = await SharedPreferences.getInstance();
    final json = prefs.getString(userKey);
    if (json == null) return null;
    if (!await hasToken()) {
      await prefs.remove(userKey);
      return null;
    }
    final decoded = jsonDecode(json);
    return decoded is Map<String, dynamic> ? decoded : null;
  }

  Future<void> saveUser(Map<String, dynamic> user) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(userKey, jsonEncode(user));
  }

  /// Signed out: the token and the user.
  Future<void> clear() async {
    await clearToken();
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(userKey);
  }
}
