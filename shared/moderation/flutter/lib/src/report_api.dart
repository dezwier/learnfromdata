import 'dart:typed_data';

/// Report reasons; the backend accepts the same codes (`lfd_moderation.REASONS`).
const List<String> kReportReasons = [
  'spam',
  'harassment_or_abuse',
  'incorrect_or_misleading',
  'copyright_or_ip',
  'duplicate_or_low_quality',
  'other',
];

/// The signed-in user's latest report on a target (`GET {path}/me`).
class MyReport {
  const MyReport({
    required this.id,
    required this.status,
    required this.reasonCode,
    this.reasonText,
    required this.createdAt,
    required this.hasScreenshot,
  });

  final int id;

  /// `new`, `in_review`, `resolved` or `dismissed`.
  final String status;
  final String reasonCode;
  final String? reasonText;

  /// Local time.
  final DateTime createdAt;
  final bool hasScreenshot;

  /// Still waiting for a moderator: no second report until it is done.
  bool get isPending => status == 'new' || status == 'in_review';

  /// Only reports nobody picked up yet can be withdrawn.
  bool get canCancel => status == 'new';

  factory MyReport.fromJson(Map<String, dynamic> json) {
    return MyReport(
      id: (json['id'] as num).toInt(),
      status: json['status'] as String,
      reasonCode: json['reason_code'] as String,
      reasonText: json['reason_text'] as String?,
      createdAt: parseUtc(json['created_at'] as String),
      hasScreenshot: json['has_screenshot'] as bool? ?? false,
    );
  }

  /// The API sends naive UTC timestamps.
  static DateTime parseUtc(String raw) {
    final s = raw.trim();
    final hasZone = s.endsWith('Z') || RegExp(r'[+-]\d{2}:?\d{2}$').hasMatch(s);
    return DateTime.parse(hasZone ? s : '${s}Z').toLocal();
  }
}

/// The app's HTTP client, as four calls. Paths are relative to the app's API base.
class ReportApi {
  const ReportApi({
    required this.get,
    required this.getBytes,
    required this.postMultipart,
    required this.delete,
    this.path = '/content-reports',
  });

  /// Returns decoded JSON (null for a JSON null).
  final Future<Object?> Function(String path, Map<String, String> query) get;
  final Future<List<int>> Function(String path) getBytes;
  final Future<void> Function(
    String path,
    Map<String, String> fields, {
    List<int>? file,
    String? fileName,
  }) postMultipart;
  final Future<void> Function(String path) delete;
  final String path;

  Future<MyReport?> mine(String targetType, Object targetId) async {
    final json = await get('$path/me', {
      'target_type': targetType,
      'target_id': '$targetId',
    });
    if (json == null) return null;
    return MyReport.fromJson(Map<String, dynamic>.from(json as Map));
  }

  Future<Uint8List> screenshot(int reportId) async =>
      Uint8List.fromList(await getBytes('$path/me/screenshot?report_id=$reportId'));

  Future<void> submit({
    required String targetType,
    required Object targetId,
    required String reasonCode,
    String? reasonText,
    Map<String, String> extra = const {},
    List<int>? screenshot,
    String? screenshotName,
  }) {
    final text = reasonText?.trim() ?? '';
    final hasFile = screenshot != null && screenshot.isNotEmpty;
    return postMultipart(
      path,
      {
        ...extra,
        'target_type': targetType,
        'target_id': '$targetId',
        'reason_code': reasonCode,
        if (text.isNotEmpty) 'reason_text': text,
      },
      file: hasFile ? screenshot : null,
      fileName: hasFile ? (screenshotName ?? 'screenshot.jpg') : null,
    );
  }

  Future<void> cancel(int reportId) => delete('$path/me?report_id=$reportId');
}
