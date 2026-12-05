/// Every text on the report sheet. English defaults; apps pass their translations.
class ReportStrings {
  const ReportStrings({
    this.title = 'Report',
    this.reason = 'Reason',
    this.details = 'Details',
    this.addScreenshot = 'Add screenshot',
    this.removeScreenshot = 'Remove',
    this.submit = 'Submit report',
    this.submitting = 'Submitting...',
    this.sent = 'Report submitted',
    this.cancel = 'Cancel report',
    this.cancelled = 'Report cancelled',
    this.failed = 'Something went wrong. Please try again.',
    this.loadFailed = 'Could not load your earlier report.',
    this.retry = 'Retry',
    this.pendingTitle = 'Report received',
    this.pendingBody = 'Your report has been submitted and is being reviewed.',
    this.pendingDetails = 'Your report',
    this.submittedAt = 'Submitted',
    this.status = 'Status',
    this.notes = 'Notes',
    this.screenshot = 'Screenshot',
    this.screenshotFailed = 'Could not load the screenshot.',
    this.resolved = 'Your earlier report was resolved. You can report again below.',
    this.dismissed = 'Your earlier report was dismissed. You can report again below.',
    this.reasons = const {
      'spam': 'Spam',
      'harassment_or_abuse': 'Harassment or abuse',
      'incorrect_or_misleading': 'Incorrect or misleading',
      'copyright_or_ip': 'Copyright or IP',
      'duplicate_or_low_quality': 'Duplicate or low quality',
      'other': 'Other',
    },
    this.statuses = const {
      'new': 'New',
      'in_review': 'In review',
      'resolved': 'Resolved',
      'dismissed': 'Dismissed',
    },
  });

  final String title;
  final String reason;
  final String details;
  final String addScreenshot;
  final String removeScreenshot;
  final String submit;
  final String submitting;
  final String sent;
  final String cancel;
  final String cancelled;
  final String failed;
  final String loadFailed;
  final String retry;
  final String pendingTitle;
  final String pendingBody;
  final String pendingDetails;
  final String submittedAt;
  final String status;
  final String notes;
  final String screenshot;
  final String screenshotFailed;
  final String resolved;
  final String dismissed;
  final Map<String, String> reasons;
  final Map<String, String> statuses;

  String reasonLabel(String code) => reasons[code] ?? code;
  String statusLabel(String code) => statuses[code] ?? code;
}
