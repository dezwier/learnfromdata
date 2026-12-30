import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';

import 'api_exception.dart';

/// A file in a multipart request.
class ApiFile {
  const ApiFile(this.field, this.bytes, {required this.filename, this.contentType});

  final String field;
  final List<int> bytes;
  final String filename;

  /// e.g. `image/jpeg`; left out when empty or not a valid media type.
  final String? contentType;
}

/// The HTTP client of a Learn from Data app (../SPEC.md, "In the app").
///
/// - Sends the user's token (`Authorization: Bearer`), from [token].
/// - On a 401, gets a new token once through [refresh] (one refresh at a time, shared by every
///   request waiting on it) and sends the request again; if that fails too, calls
///   [onUnauthorized] (sign out, "Session expired").
/// - On a 403 `app_check_failed`, gets a new App Check token once through [renewAppCheck] and
///   sends the request again.
/// - Retries a GET after a network error or a 502/503/504, with backoff.
/// - Times out after [timeout] ([uploadTimeout] for multipart), unless they are null.
/// - JSON methods ([get], [post], ...) decode the body and throw [ApiException] for anything
///   else than 2xx, with the API's code, message and `retryAfter`. The raw methods ([send],
///   [sendMultipart]) return the response as it is, for an app that maps errors itself.
class ApiClient {
  ApiClient({
    required this.baseUrl,
    this.token,
    this.refresh,
    this.onUnauthorized,
    this.headers,
    this.renewAppCheck,
    http.Client? client,
    this.timeout = const Duration(seconds: 30),
    this.uploadTimeout = const Duration(minutes: 2),
    this.getAttempts = 3,
    this.retryDelay = const Duration(milliseconds: 300),
  }) : _client = client;

  /// Prefix of every relative path, e.g. `https://api.example.com/api/v1`.
  final String baseUrl;

  /// The current token, or null when signed out.
  final FutureOr<String?> Function()? token;

  /// Gets a new token (e.g. a new Firebase exchange): true when there is one, false when it was
  /// refused (the session is over). It throws when it could not be tried (no network, the API
  /// down); the 401 then goes back to the caller without [onUnauthorized].
  final Future<bool> Function()? refresh;

  /// Called with the response of a request whose 401 a refresh was refused for.
  final void Function(http.Response response)? onUnauthorized;

  /// Extra headers on every request (an app's client key, the app version).
  final Map<String, String> Function()? headers;

  /// Gets a new App Check token (lfd_app_check `LfdAppCheck.renew`): true when [headers] now
  /// carries another one. Asked once for a request the API refused with a 403
  /// `app_check_failed` (the token had expired, say, while the app was in the background); the
  /// request then goes again.
  final Future<bool> Function()? renewAppCheck;

  final http.Client? _client;

  /// How long a request may take; null: no limit (a request can also pass its own).
  final Duration? timeout;
  final Duration? uploadTimeout;

  /// Tries of a GET, the first one included.
  final int getAttempts;

  /// The wait before the second try; it grows with each try.
  final Duration retryDelay;

  Future<bool?>? _refreshing;

  // JSON ------------------------------------------------------------------------------------

  /// GET [path] (relative to [baseUrl], or a full URL); the decoded body, null when empty.
  /// [retry] false: one try (a check that must not hold up start-up).
  Future<Object?> get(
    String path, {
    Map<String, String>? query,
    Map<String, String>? headers,
    bool skipAuth = false,
    bool retry = true,
  }) async =>
      _decode(await _ok(send('GET', path, query: query, headers: headers, skipAuth: skipAuth, retry: retry)));

  Future<Object?> post(
    String path, {
    Object? body,
    Map<String, String>? query,
    Map<String, String>? headers,
    String? idempotencyKey,
    bool skipAuth = false,
  }) async =>
      _decode(await _ok(send('POST', path,
          body: body,
          query: query,
          headers: headers,
          idempotencyKey: idempotencyKey,
          skipAuth: skipAuth)));

  Future<Object?> put(String path, {Object? body, Map<String, String>? headers}) async =>
      _decode(await _ok(send('PUT', path, body: body, headers: headers)));

  Future<Object?> patch(String path, {Object? body, Map<String, String>? headers}) async =>
      _decode(await _ok(send('PATCH', path, body: body, headers: headers)));

  Future<Object?> delete(String path, {Object? body, Map<String, String>? headers}) async =>
      _decode(await _ok(send('DELETE', path, body: body, headers: headers)));

  /// GET [path] as bytes (an image, a file).
  Future<Uint8List> getBytes(String path, {Map<String, String>? headers, bool skipAuth = false}) async =>
      (await _ok(send('GET', path, headers: headers, skipAuth: skipAuth))).bodyBytes;

  /// A multipart request (an upload); the decoded body, null when empty or not JSON.
  Future<Object?> multipart(
    String path, {
    String method = 'POST',
    List<ApiFile> files = const [],
    Map<String, String>? fields,
    Map<String, String>? headers,
  }) async {
    final response = await _ok(
        sendMultipart(path, method: method, files: files, fields: fields, headers: headers));
    final type = response.headers['content-type'] ?? '';
    return type.contains('json') ? _decode(response) : null;
  }

  // Raw -------------------------------------------------------------------------------------

  /// Sends one request and returns its response, whatever the status.
  ///
  /// [body] is sent as JSON unless it is a String or bytes. A GET is retried unless [retry] is
  /// false; nothing else is. Throws [ApiException.network] when there is no answer.
  Future<http.Response> send(
    String method,
    String path, {
    Object? body,
    Map<String, String>? query,
    Map<String, String>? headers,
    String? idempotencyKey,
    bool skipAuth = false,
    Duration? timeout,
    http.Client? client,
    bool retry = true,
  }) {
    final uri = this.uri(path, query);
    final encoded = body == null || body is String || body is List<int> ? body : jsonEncode(body);
    final retries = method == 'GET' && retry ? getAttempts : 1;
    return _withAuth(skipAuth, (auth) async {
      final request = http.Request(method, uri)
        ..headers.addAll(_headers(auth, headers, json: body != null && body is! List<int>));
      if (idempotencyKey != null) request.headers['Idempotency-Key'] = idempotencyKey;
      if (encoded is String) request.body = encoded;
      if (encoded is List<int>) request.bodyBytes = encoded;
      return _retrying(retries, () => _send(request, client, timeout ?? this.timeout));
    });
  }

  /// Sends a multipart request (an upload) and returns its response, whatever the status.
  Future<http.Response> sendMultipart(
    String path, {
    String method = 'POST',
    List<ApiFile> files = const [],
    Map<String, String>? fields,
    Map<String, String>? headers,
    bool skipAuth = false,
    Duration? timeout,
    http.Client? client,
  }) {
    final uri = this.uri(path);
    return _withAuth(skipAuth, (auth) {
      final request = http.MultipartRequest(method, uri)
        ..headers.addAll(_headers(auth, headers, json: false))
        ..fields.addAll(fields ?? const {});
      for (final file in files) {
        request.files.add(http.MultipartFile.fromBytes(file.field, file.bytes,
            filename: file.filename, contentType: _mediaType(file.contentType)));
      }
      return _send(request, client, timeout ?? uploadTimeout);
    });
  }

  /// [path] joined to [baseUrl] (a full URL is kept), with [query].
  Uri uri(String path, [Map<String, String>? query]) {
    final full = path.startsWith('http://') || path.startsWith('https://')
        ? path
        : '$baseUrl${path.startsWith('/') || path.isEmpty ? '' : '/'}$path';
    final parsed = Uri.parse(full);
    return query == null || query.isEmpty
        ? parsed
        : parsed.replace(queryParameters: {...parsed.queryParameters, ...query});
  }

  // Inside ----------------------------------------------------------------------------------

  /// Sends with the current token; on a 401, refreshes once and sends again.
  Future<http.Response> _withAuth(
    bool skipAuth,
    Future<http.Response> Function(String? auth) send,
  ) async {
    final sent = skipAuth ? null : await token?.call();
    // Each try builds its headers anew, so one after a renewal carries the new App Check token.
    Future<http.Response> attempt(String? auth) async {
      final response = await send(auth);
      return await _appCheckRenewed(response) ? send(auth) : response;
    }

    var response = await attempt(sent);
    if (skipAuth || response.statusCode != 401) return response;
    final renewed = await _refreshed(sent);
    if (renewed == true) {
      response = await attempt(await token?.call());
    }
    // A refresh that could not be tried (it threw: no network, the API down) says nothing about
    // the session: the 401 goes back to the caller, and the next request tries again.
    if (response.statusCode == 401 && renewed != null) onUnauthorized?.call(response);
    return response;
  }

  /// True when [response] is the API refusing the App Check token and [renewAppCheck] got
  /// another one. A renewal that throws leaves the response as it is.
  Future<bool> _appCheckRenewed(http.Response response) async {
    final renew = renewAppCheck;
    if (renew == null || response.statusCode != 403) return false;
    if (ApiException.fromResponse(response).code != 'app_check_failed') return false;
    try {
      return await renew();
    } catch (_) {
      return false;
    }
  }

  /// A new token: when another request already got one since [sent] went out, that one;
  /// else one refresh, shared by every request that is waiting for it.
  ///
  /// True: there is a new token. False: the refresh was refused, the session is over. Null: the
  /// refresh threw, so nobody could say.
  Future<bool?> _refreshed(String? sent) async {
    final current = await token?.call();
    if (current != null && current.isNotEmpty && current != sent) return true;
    final refresh = this.refresh;
    if (refresh == null) return false;
    return _refreshing ??= refresh()
        .then<bool?>((renewed) => renewed)
        .catchError((Object _) => null)
        .whenComplete(() => _refreshing = null);
  }

  Future<http.Response> _retrying(int attempts, Future<http.Response> Function() send) async {
    for (var attempt = 1;; attempt++) {
      try {
        final response = await send();
        final transient = const {502, 503, 504}.contains(response.statusCode);
        if (!transient || attempt >= attempts) return response;
      } on ApiException catch (error) {
        if (!error.isNetwork || attempt >= attempts) rethrow;
      }
      await Future<void>.delayed(retryDelay * attempt);
    }
  }

  Future<http.Response> _send(http.BaseRequest request, http.Client? client, Duration? timeout) async {
    // A request can go out once: a retry sends a copy.
    final copy = _copy(request);
    try {
      final via = client ?? _client;
      final sent = via == null ? copy.send() : via.send(copy);
      final streamed = await (timeout == null ? sent : sent.timeout(timeout));
      final read = http.Response.fromStream(streamed);
      return await (timeout == null ? read : read.timeout(timeout));
    } on ApiException {
      rethrow;
    } catch (error) {
      // SocketException, ClientException, TimeoutException, HandshakeException, ...
      throw ApiException.network(error);
    }
  }

  http.BaseRequest _copy(http.BaseRequest request) {
    if (request is http.Request) {
      return http.Request(request.method, request.url)
        ..headers.addAll(request.headers)
        ..bodyBytes = request.bodyBytes;
    }
    return request; // multipart: never retried, each try builds its own
  }

  /// The client's token wins over an `Authorization` in [extra] (so a request sent again after a
  /// refresh carries the new one); with skipAuth, the caller's own header goes as it is.
  Map<String, String> _headers(String? auth, Map<String, String>? extra, {required bool json}) => {
        if (json) 'Content-Type': 'application/json',
        ...?headers?.call(),
        ...?extra,
        if (auth != null && auth.isNotEmpty) 'Authorization': 'Bearer $auth',
      };

  Future<http.Response> _ok(Future<http.Response> pending) async {
    final response = await pending;
    if (response.statusCode >= 200 && response.statusCode < 300) return response;
    throw ApiException.fromResponse(response);
  }

  Object? _decode(http.Response response) {
    if (response.bodyBytes.isEmpty) return null;
    try {
      return jsonDecode(utf8.decode(response.bodyBytes));
    } on FormatException {
      return null;
    }
  }

  static MediaType? _mediaType(String? value) {
    if (value == null || value.trim().isEmpty) return null;
    try {
      return MediaType.parse(value);
    } on FormatException {
      return null;
    }
  }
}
