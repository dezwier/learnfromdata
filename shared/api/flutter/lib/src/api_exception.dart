import 'dart:convert';

import 'package:http/http.dart' as http;

/// A request that failed: an HTTP error ([status] >= 400) or no answer at all ([status] 0).
///
/// Reads both error shapes of the apps' APIs (../SPEC.md, "Errors"):
/// `{"detail": ..., "code": ..., "retry_after": ...}` and
/// `{"code": ..., "message": ..., "details": {"retry_after": ...}}`, plus the `Retry-After` header.
class ApiException implements Exception {
  ApiException(
    this.status,
    this.message, {
    this.code,
    this.retryAfter,
    this.body,
    this.cause,
  });

  /// No answer: offline, DNS, refused, timed out.
  ApiException.network(Object this.cause)
      : status = 0,
        message = 'Network error: $cause',
        code = 'network',
        retryAfter = null,
        body = null;

  factory ApiException.fromResponse(http.Response response) {
    final status = response.statusCode;
    Object? body;
    if (response.body.isNotEmpty) {
      try {
        body = jsonDecode(response.body);
      } on FormatException {
        body = null;
      }
    }
    String? code;
    String? message;
    num? retry;
    if (body is Map) {
      final details = body['details'];
      code = body['code']?.toString();
      message = _message(body['message']) ?? _message(body['detail']);
      final raw = body['retry_after'] ?? (details is Map ? details['retry_after'] : null);
      retry = raw is num ? raw : num.tryParse('${raw ?? ''}');
    }
    retry ??= num.tryParse(response.headers['retry-after'] ?? '');
    return ApiException(
      status,
      message ?? _fallback(status),
      code: code,
      retryAfter: retry == null ? null : Duration(milliseconds: (retry * 1000).round()),
      body: body,
    );
  }

  /// The HTTP status; 0 when there was no answer.
  final int status;

  /// Something to show or log: the API's message, else a generic one.
  final String message;

  /// The API's error code (`rate_limited`, `ai_user_limit`, `ai_spend_limit`, an app's own), if any.
  final String? code;

  /// When to try again (429 and 503), from the body or the `Retry-After` header.
  final Duration? retryAfter;

  /// The decoded error body (a map for the apps' errors, a list for some validation errors).
  final Object? body;

  /// The underlying error for a network failure.
  final Object? cause;

  bool get isNetwork => status == 0;
  bool get isUnauthorized => status == 401;
  bool get isForbidden => status == 403;
  bool get isNotFound => status == 404;
  bool get isValidation => status == 422;
  bool get isServer => status >= 500;

  /// Too many requests, or a spend cap (the app's or this user's AI allowance for today).
  bool get isRateLimited => status == 429;

  /// A daily AI cap: this user's allowance (`ai_user_limit`) or the whole app's (`ai_spend_limit`).
  bool get isAiLimit => code == 'ai_user_limit' || code == 'ai_spend_limit';

  @override
  String toString() => message;

  static String? _message(Object? value) {
    if (value == null) return null;
    if (value is String) return value.isEmpty ? null : value;
    if (value is Map) return _message(value['message'] ?? value['msg']);
    if (value is List && value.isNotEmpty) return _message(value.first);
    return value.toString();
  }

  static String _fallback(int status) {
    if (status == 429) return 'Too many requests. Try again in a moment.';
    if (status >= 500) return 'Server error ($status)';
    return 'Request failed ($status)';
  }
}
