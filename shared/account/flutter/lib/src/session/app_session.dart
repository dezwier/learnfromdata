import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

import '../account_exception.dart';
import 'account_api.dart';
import 'session_store.dart';

/// The app session (../../SPEC.md, Session): a Firebase ID token traded for
/// the app's JWT, kept in [store], renewed from Firebase, and the hook for a
/// session that expired.
///
/// The app's `AccountBackend.signedIn` calls [start], `signedOut` calls [end].
/// Its `ApiClient` reads `store.token`, renews with [refresh] and reports a
/// 401 it could not fix to [unauthorized]:
///
/// ```dart
/// final api = ApiClient(
///   baseUrl: '...',
///   token: store.token,
///   refresh: session.refresh,             // optional: renew on a 401
///   onUnauthorized: session.unauthorized, // calls session.onExpired
/// );
/// ```
class AppSession {
  AppSession({
    required this.store,
    required this.api,
    FirebaseAuth? auth,
    this.onExpired,
    this.quietAfterEnd = const Duration(seconds: 8),
    DateTime Function()? now,
  })  : _auth = auth,
        _now = now ?? DateTime.now;

  final SessionStore store;
  final AccountApi api;

  /// The session ended on the server side (a 401 a refresh did not fix):
  /// sign out, say "Session expired". Not called while [quiet].
  void Function()? onExpired;

  /// After [end] or [endQuietly], requests still in flight get 401s: those
  /// are not an expired session.
  final Duration quietAfterEnd;

  final FirebaseAuth? _auth;
  final DateTime Function() _now;
  DateTime? _quietUntil;

  FirebaseAuth get _firebase => _auth ?? FirebaseAuth.instance;

  /// Trades [idToken] for the app's JWT and stores it with the user.
  Future<SessionGrant> start(String idToken, {Map<String, Object?> extra = const {}}) async {
    final grant = await api.exchange(idToken, extra: extra);
    await store.saveToken(grant.token);
    await store.saveUser(grant.user);
    _quietUntil = null;
    return grant;
  }

  /// A new JWT from the signed-in Firebase user, without asking the user
  /// anything. False when the session is over: no Firebase user, Firebase says
  /// the user is gone, or the backend refuses. When nobody could say (no
  /// network, a time-out, a server error) it throws, and `ApiClient` leaves
  /// the session alone.
  Future<bool> refresh() async {
    final user = _firebase.currentUser;
    if (user == null) return false;
    final String? idToken;
    try {
      idToken = await user.getIdToken(true);
    } on FirebaseAuthException catch (e) {
      if (firebaseUserIsGone(e.code)) return false;
      rethrow;
    }
    if (idToken == null || idToken.isEmpty) return false;
    try {
      await start(idToken);
      return true;
    } on AccountException {
      return false;
    }
  }

  /// Signed out: forget the token and the user.
  Future<void> end() async {
    _quietFor();
    await store.clear();
  }

  /// The account is being deleted: stop signing requests and treat their
  /// 401s as expected until the sign-out that follows.
  Future<void> endQuietly() async {
    _quietFor();
    await store.clearToken();
  }

  /// True shortly after the session ended on purpose.
  bool get quiet {
    final until = _quietUntil;
    return until != null && _now().isBefore(until);
  }

  /// For `ApiClient.onUnauthorized`: calls [onExpired] unless [quiet].
  void unauthorized([http.Response? response]) {
    if (quiet) return;
    onExpired?.call();
  }

  void _quietFor() => _quietUntil = _now().add(quietAfterEnd);
}
