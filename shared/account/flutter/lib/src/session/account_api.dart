import 'package:lfd_api/lfd_api.dart';

import '../account_exception.dart';

/// What `POST /auth/firebase` gave: the app's JWT and the user.
class SessionGrant {
  const SessionGrant({required this.token, required this.user, this.body = const {}});

  final String token;

  /// The user as the API sent it; the app turns it into its own model.
  final Map<String, dynamic> user;

  /// The whole reply, for an app that reads more from it.
  final Map<String, dynamic> body;
}

/// The account calls every app's API has (../../SPEC.md, Backend), through the
/// app's `ApiClient` from lfd_api.
///
/// [prefix] goes before each path when the client's base URL stops short of
/// the API version (Mesozoica: `/api/v1`).
class AccountApi {
  AccountApi(this.api, {this.prefix = ''});

  final ApiClient api;
  final String prefix;

  /// `POST /auth/firebase`: a Firebase ID token for the app's session.
  ///
  /// Throws [AccountException] when the backend refuses: 409 `email_in_use`
  /// ([AccountError.emailInUse]) or 401/403 (sign in again), so
  /// `AccountController` signs out. Other failures are [ApiException]s.
  Future<SessionGrant> exchange(String idToken, {Map<String, Object?> extra = const {}}) async {
    final Object? body;
    try {
      body = await api.post('$prefix/auth/firebase', body: {'id_token': idToken, ...extra}, skipAuth: true);
    } on ApiException catch (e) {
      if (e.status == 409) {
        throw const AccountException(
          AccountError.emailInUse,
          'This email already has an account. Sign in with your original '
          'method, then link this one in Account settings.',
        );
      }
      if (e.status == 401 || e.status == 403) {
        throw const AccountException(AccountError.unknown, 'Please sign in again.');
      }
      rethrow;
    }
    final map = body is Map<String, dynamic> ? body : const <String, dynamic>{};
    final token = map['access_token'];
    final user = map['user'];
    if (token is! String || token.isEmpty || user is! Map<String, dynamic>) {
      throw const AccountException(AccountError.unknown, 'Sign-in did not return a session. Try again.');
    }
    return SessionGrant(token: token, user: user, body: map);
  }

  /// `GET /auth/check-username`: whether [username] is free.
  Future<bool> usernameAvailable(String username) async {
    final body = await api.get('$prefix/auth/check-username', query: {'username': username});
    return body is Map && body['available'] == true;
  }

  /// `PATCH /auth/update-profile` with the fields given (null ones are left
  /// out) and the app's own [extra] fields; the updated user.
  Future<Map<String, dynamic>> updateProfile({
    String? username,
    String? fullName,
    Map<String, Object?> extra = const {},
  }) async {
    final body = await api.patch('$prefix/auth/update-profile', body: {
      if (username != null) 'username': username,
      if (fullName != null) 'full_name': fullName,
      ...extra,
    });
    return _user(body);
  }

  /// `POST /auth/upload-profile-image` (multipart, field `file`); the updated user.
  Future<Map<String, dynamic>> uploadProfileImage(
    List<int> bytes, {
    String filename = 'profile.jpg',
    String? contentType,
  }) async {
    final body = await api.multipart(
      '$prefix/auth/upload-profile-image',
      files: [ApiFile('file', bytes, filename: filename, contentType: contentType)],
    );
    return _user(body);
  }

  /// `DELETE /account/data`: the user's app data; the account stays.
  Future<void> deleteData() async {
    await api.delete('$prefix/account/data');
  }

  /// `DELETE /account`: app rows, files and the Firebase user.
  Future<void> deleteAccount() async {
    await api.delete('$prefix/account');
  }

  static Map<String, dynamic> _user(Object? body) {
    final user = body is Map ? body['user'] : null;
    if (user is Map<String, dynamic>) return user;
    throw const AccountException(AccountError.unknown, 'Something went wrong. Try again.');
  }
}
