import 'dart:convert';
import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:package_info_plus/package_info_plus.dart';

/// Where every app sends feedback: one endpoint for the website and the apps.
const String kFeedbackUrl = 'https://learnfromdata.ai/api/feedback';

/// Texts of the sheet. English defaults; apps pass translations.
class FeedbackStrings {
  const FeedbackStrings({
    this.title = 'Send feedback',
    this.intro = 'Questions, ideas or something not working? We read every message.',
    this.email = 'Your email',
    this.emailHint = 'So we can answer you',
    this.message = 'Message',
    this.send = 'Send',
    this.sending = 'Sending...',
    this.sent = 'Thanks! Your message is on its way.',
    this.invalidEmail = 'Enter a valid email address.',
    this.emptyMessage = 'Write a message first.',
    this.failed = 'Could not send it right now. Please try again in a moment.',
    this.tooMany = 'Too many messages. Please try again later.',
  });

  final String title;
  final String intro;
  final String email;
  final String emailHint;
  final String message;
  final String send;
  final String sending;
  final String sent;
  final String invalidEmail;
  final String emptyMessage;
  final String failed;
  final String tooMany;
}

/// Sends one message. Throws [FeedbackException] when it was not delivered.
Future<void> sendFeedback({
  required String source,
  required String email,
  required String message,
  String? appVersion,
  String url = kFeedbackUrl,
  http.Client? client,
}) async {
  final c = client ?? http.Client();
  try {
    final response = await c.post(
      Uri.parse(url),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'source': source,
        'email': email.trim(),
        'message': message.trim(),
        if (appVersion != null) 'app_version': appVersion,
        'platform': _platform(),
      }),
    );
    if (response.statusCode >= 300) throw FeedbackException(response.statusCode);
  } finally {
    if (client == null) c.close();
  }
}

class FeedbackException implements Exception {
  const FeedbackException(this.status);

  /// HTTP status; 429 means too many messages.
  final int status;

  @override
  String toString() => 'FeedbackException($status)';
}

String _platform() {
  if (kIsWeb) return 'web';
  try {
    return Platform.operatingSystem;
  } catch (_) {
    return 'unknown';
  }
}

/// The send sheet. [source] names the app (`talivo`, `mesozoica`, ...); [email]
/// prefills the signed-in user's address; [appVersion] defaults to the installed
/// version. True when a message was sent.
Future<bool> showFeedbackSheet(
  BuildContext context, {
  required String source,
  String? email,
  String? appVersion,
  FeedbackStrings strings = const FeedbackStrings(),
  String url = kFeedbackUrl,
  http.Client? client,
}) async {
  final sent = await showModalBottomSheet<bool>(
    context: context,
    isScrollControlled: true,
    showDragHandle: true,
    builder: (_) => FeedbackSheet(
      source: source,
      email: email,
      appVersion: appVersion,
      strings: strings,
      url: url,
      client: client,
    ),
  );
  return sent ?? false;
}

class FeedbackSheet extends StatefulWidget {
  const FeedbackSheet({
    super.key,
    required this.source,
    this.email,
    this.appVersion,
    this.strings = const FeedbackStrings(),
    this.url = kFeedbackUrl,
    this.client,
  });

  final String source;
  final String? email;

  /// Defaults to the installed version (package_info_plus).
  final String? appVersion;
  final FeedbackStrings strings;
  final String url;
  final http.Client? client;

  @override
  State<FeedbackSheet> createState() => _FeedbackSheetState();
}

class _FeedbackSheetState extends State<FeedbackSheet> {
  late final _email = TextEditingController(text: widget.email ?? '');
  final _message = TextEditingController();
  bool _busy = false;
  String? _error;

  FeedbackStrings get s => widget.strings;

  @override
  void dispose() {
    _email.dispose();
    _message.dispose();
    super.dispose();
  }

  Future<String?> _version() async {
    if (widget.appVersion != null) return widget.appVersion;
    try {
      final info = await PackageInfo.fromPlatform().timeout(const Duration(seconds: 2));
      return '${info.version}+${info.buildNumber}';
    } catch (_) {
      return null;
    }
  }

  Future<void> _send() async {
    final email = _email.text.trim();
    if (!RegExp(r'^[^@\s]+@[^@\s]+\.[^@\s]+$').hasMatch(email)) {
      setState(() => _error = s.invalidEmail);
      return;
    }
    if (_message.text.trim().isEmpty) {
      setState(() => _error = s.emptyMessage);
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await sendFeedback(
        source: widget.source,
        email: email,
        message: _message.text,
        appVersion: await _version(),
        url: widget.url,
        client: widget.client,
      );
      if (!mounted) return;
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(s.sent)));
      Navigator.of(context).pop(true);
    } on FeedbackException catch (e) {
      if (mounted) setState(() => _error = e.status == 429 ? s.tooMany : s.failed);
    } catch (_) {
      if (mounted) setState(() => _error = s.failed);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    InputDecoration field(String label, {String? hint}) => InputDecoration(
          labelText: label,
          hintText: hint,
          alignLabelWithHint: true,
          border: OutlineInputBorder(borderRadius: BorderRadius.circular(8)),
        );
    return Padding(
      padding: EdgeInsets.fromLTRB(
        20,
        0,
        20,
        20 + MediaQuery.viewInsetsOf(context).bottom + MediaQuery.paddingOf(context).bottom,
      ),
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(s.title, style: theme.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.bold)),
            const SizedBox(height: 6),
            Text(s.intro, style: theme.textTheme.bodyMedium),
            const SizedBox(height: 16),
            TextField(
              controller: _email,
              enabled: !_busy,
              keyboardType: TextInputType.emailAddress,
              autocorrect: false,
              decoration: field(s.email, hint: s.emailHint),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _message,
              enabled: !_busy,
              minLines: 4,
              maxLines: 8,
              maxLength: 4000,
              textCapitalization: TextCapitalization.sentences,
              decoration: field(s.message),
            ),
            if (_error != null)
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Text(_error!, style: TextStyle(color: theme.colorScheme.error)),
              ),
            FilledButton(
              onPressed: _busy ? null : _send,
              child: Text(_busy ? s.sending : s.send),
            ),
          ],
        ),
      ),
    );
  }
}
