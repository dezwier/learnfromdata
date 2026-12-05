import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:intl/intl.dart';

import 'report_api.dart';
import 'report_strings.dart';

/// What the user chose when the sheet closed after a report was sent.
class ReportResult {
  const ReportResult({required this.option});

  /// The extra checkbox ([showReportSheet] `option`), e.g. "Also block this user".
  final bool option;
}

/// Opens the report sheet for one target. Returns null when closed without sending.
///
/// Shows the user's pending report instead of the form while it is being
/// reviewed. [extra] goes along as form fields (the app's own, e.g. which side
/// of a card). [describeError] turns an API error into a message; [onMessage]
/// shows it (a SnackBar by default).
Future<ReportResult?> showReportSheet(
  BuildContext context, {
  required ReportApi api,
  required String targetType,
  required Object targetId,
  ReportStrings strings = const ReportStrings(),
  String? subtitle,
  Map<String, String> extra = const {},
  bool allowScreenshot = true,
  String? option,
  String? optionHint,
  String Function(Object error)? describeError,
  void Function(String message, bool isError)? onMessage,
}) {
  return showModalBottomSheet<ReportResult>(
    context: context,
    isScrollControlled: true,
    backgroundColor: Colors.transparent,
    builder: (sheetContext) => Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(sheetContext).bottom),
      child: DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.9,
        minChildSize: 0.25,
        maxChildSize: 0.9,
        builder: (_, scrollController) => ReportSheet(
          api: api,
          targetType: targetType,
          targetId: targetId,
          strings: strings,
          subtitle: subtitle,
          extra: extra,
          allowScreenshot: allowScreenshot,
          option: option,
          optionHint: optionHint,
          describeError: describeError,
          onMessage: onMessage,
          scrollController: scrollController,
        ),
      ),
    ),
  );
}

class ReportSheet extends StatefulWidget {
  const ReportSheet({
    super.key,
    required this.api,
    required this.targetType,
    required this.targetId,
    this.strings = const ReportStrings(),
    this.subtitle,
    this.extra = const {},
    this.allowScreenshot = true,
    this.option,
    this.optionHint,
    this.describeError,
    this.onMessage,
    this.scrollController,
  });

  final ReportApi api;
  final String targetType;
  final Object targetId;
  final ReportStrings strings;
  final String? subtitle;
  final Map<String, String> extra;
  final bool allowScreenshot;
  final String? option;
  final String? optionHint;
  final String Function(Object error)? describeError;
  final void Function(String message, bool isError)? onMessage;
  final ScrollController? scrollController;

  @override
  State<ReportSheet> createState() => _ReportSheetState();
}

class _ReportSheetState extends State<ReportSheet> {
  final _details = TextEditingController();
  String _reason = kReportReasons.first;
  Uint8List? _shot;
  String? _shotName;
  bool _option = false;
  bool _busy = false;
  bool _loading = true;
  bool _loadFailed = false;
  bool _sent = false;
  MyReport? _mine;

  ReportStrings get s => widget.strings;
  String get _draftKey => '${widget.targetType}:${widget.targetId}';

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    if (!_sent && !(_mine?.isPending ?? false)) _keepDraft();
    _details.dispose();
    super.dispose();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _loadFailed = false;
    });
    try {
      final mine = await widget.api.mine(widget.targetType, widget.targetId);
      if (!mounted) return;
      if (mine == null || !mine.isPending) _restoreDraft();
      setState(() {
        _mine = mine;
        _loading = false;
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _loadFailed = true;
      });
    }
  }

  void _restoreDraft() {
    final draft = _Drafts.take(_draftKey);
    if (draft == null) return;
    if (kReportReasons.contains(draft.reason)) _reason = draft.reason;
    _details.text = draft.details;
    _shot = draft.shot;
    _shotName = draft.shotName;
  }

  void _keepDraft() {
    final empty = _reason == kReportReasons.first && _details.text.trim().isEmpty && _shot == null;
    if (empty) {
      _Drafts.remove(_draftKey);
    } else {
      _Drafts.put(_draftKey, _Draft(_reason, _details.text, _shot, _shotName, DateTime.now()));
    }
  }

  void _say(String message, {bool error = false}) {
    if (widget.onMessage != null) {
      widget.onMessage!(message, error);
    } else {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(message)));
    }
  }

  String _error(Object e) => widget.describeError?.call(e) ?? s.failed;

  Future<void> _pick() async {
    final file = await ImagePicker().pickImage(source: ImageSource.gallery, imageQuality: 85);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (!mounted) return;
    setState(() {
      _shot = bytes;
      _shotName = file.name;
    });
  }

  Future<void> _submit() async {
    if (_busy) return;
    setState(() => _busy = true);
    try {
      await widget.api.submit(
        targetType: widget.targetType,
        targetId: widget.targetId,
        reasonCode: _reason,
        reasonText: _details.text,
        extra: widget.extra,
        screenshot: _shot,
        screenshotName: _shotName,
      );
      _sent = true;
      _Drafts.remove(_draftKey);
      if (!mounted) return;
      _say(s.sent);
      Navigator.of(context).pop(ReportResult(option: _option));
    } catch (e) {
      if (mounted) _say(_error(e), error: true);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _cancel(MyReport mine) async {
    setState(() => _busy = true);
    try {
      await widget.api.cancel(mine.id);
      if (!mounted) return;
      _say(s.cancelled);
      await _load();
    } catch (e) {
      if (mounted) _say(_error(e), error: true);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final mine = _mine;
    final List<Widget> body;
    if (_loading) {
      body = const [
        Padding(padding: EdgeInsets.all(32), child: Center(child: CircularProgressIndicator())),
      ];
    } else if (_loadFailed) {
      body = [
        Text(s.loadFailed, style: theme.textTheme.bodyLarge),
        const SizedBox(height: 16),
        FilledButton(onPressed: _load, child: Text(s.retry)),
      ];
    } else if (mine != null && mine.isPending) {
      body = _pending(theme, mine);
    } else {
      body = [
        if (mine != null) ...[
          Text(mine.status == 'resolved' ? s.resolved : s.dismissed, style: theme.textTheme.bodyMedium),
          const SizedBox(height: 16),
        ],
        ..._form(theme),
      ];
    }

    return Material(
      color: theme.colorScheme.surface,
      borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
      clipBehavior: Clip.antiAlias,
      child: ListView(
        controller: widget.scrollController,
        keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
        padding: EdgeInsets.fromLTRB(16, 12, 8, 24 + MediaQuery.paddingOf(context).bottom),
        children: [
          Center(
            child: Container(
              width: 40,
              height: 4,
              decoration: BoxDecoration(
                color: theme.colorScheme.onSurface.withValues(alpha: 0.3),
                borderRadius: BorderRadius.circular(2),
              ),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: Text(
                  s.title,
                  style: theme.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.bold),
                ),
              ),
              IconButton(
                onPressed: () => Navigator.of(context).pop(),
                icon: const Icon(Icons.close),
                tooltip: MaterialLocalizations.of(context).closeButtonTooltip,
              ),
            ],
          ),
          if (widget.subtitle != null) Text(widget.subtitle!, style: theme.textTheme.bodyMedium),
          const SizedBox(height: 16),
          Padding(
            padding: const EdgeInsets.only(right: 8),
            child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: body),
          ),
        ],
      ),
    );
  }

  InputDecoration _field({String? label}) => InputDecoration(
        labelText: label,
        isDense: true,
        alignLabelWithHint: true,
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(8)),
      );

  List<Widget> _form(ThemeData theme) {
    return [
      Text(s.reason, style: theme.textTheme.titleSmall),
      const SizedBox(height: 8),
      InputDecorator(
        decoration: _field(),
        child: DropdownButtonHideUnderline(
          child: DropdownButton<String>(
            value: _reason,
            isExpanded: true,
            isDense: true,
            items: [
              for (final code in kReportReasons)
                DropdownMenuItem(value: code, child: Text(s.reasonLabel(code))),
            ],
            onChanged: _busy ? null : (v) => setState(() => _reason = v ?? _reason),
          ),
        ),
      ),
      const SizedBox(height: 16),
      Text(s.details, style: theme.textTheme.titleSmall),
      const SizedBox(height: 8),
      TextField(
        controller: _details,
        enabled: !_busy,
        minLines: 3,
        maxLines: 5,
        textCapitalization: TextCapitalization.sentences,
        onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
        decoration: _field(),
      ),
      if (widget.allowScreenshot) ...[
        const SizedBox(height: 16),
        Row(
          children: [
            OutlinedButton.icon(
              onPressed: _busy ? null : _pick,
              icon: const Icon(Icons.image_outlined, size: 20),
              label: Text(s.addScreenshot),
            ),
            if (_shot != null) ...[
              const SizedBox(width: 8),
              TextButton(
                onPressed: _busy
                    ? null
                    : () => setState(() {
                          _shot = null;
                          _shotName = null;
                        }),
                child: Text(s.removeScreenshot),
              ),
            ],
          ],
        ),
        if (_shot != null && _shotName != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(_shotName!, style: theme.textTheme.bodySmall),
          ),
      ],
      if (widget.option != null) ...[
        const SizedBox(height: 12),
        CheckboxListTile(
          value: _option,
          onChanged: _busy ? null : (v) => setState(() => _option = v ?? false),
          contentPadding: EdgeInsets.zero,
          title: Text(widget.option!),
          subtitle: widget.optionHint == null ? null : Text(widget.optionHint!),
        ),
      ],
      const SizedBox(height: 24),
      FilledButton(
        onPressed: _busy ? null : _submit,
        child: Text(_busy ? s.submitting : s.submit),
      ),
    ];
  }

  List<Widget> _pending(ThemeData theme, MyReport mine) {
    final at = DateFormat.yMMMd(Localizations.localeOf(context).toString()).add_Hm().format(mine.createdAt);
    final notes = mine.reasonText?.trim() ?? '';
    final divider = Divider(height: 17, color: theme.colorScheme.outline.withValues(alpha: 0.18));
    return [
      Text(s.pendingTitle, style: theme.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
      const SizedBox(height: 10),
      Text(s.pendingBody, style: theme.textTheme.bodyMedium?.copyWith(height: 1.45)),
      const SizedBox(height: 20),
      Text(s.pendingDetails, style: theme.textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600)),
      const SizedBox(height: 8),
      Card(
        elevation: 0,
        margin: EdgeInsets.zero,
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.55),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: BorderSide(color: theme.colorScheme.outline.withValues(alpha: 0.22)),
        ),
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              _Row(icon: Icons.schedule_outlined, label: s.submittedAt, value: at),
              divider,
              _Row(icon: Icons.flag_outlined, label: s.status, value: s.statusLabel(mine.status)),
              divider,
              _Row(icon: Icons.label_outline, label: s.reason, value: s.reasonLabel(mine.reasonCode)),
              if (notes.isNotEmpty) ...[
                divider,
                _Row(icon: Icons.edit_note_outlined, label: s.notes, value: notes),
              ],
              if (mine.hasScreenshot) ...[
                divider,
                _Row(icon: Icons.image_outlined, label: s.screenshot, value: ''),
                const SizedBox(height: 8),
                _Screenshot(load: () => widget.api.screenshot(mine.id), failed: s.screenshotFailed),
              ],
              if (mine.canCancel) ...[
                const SizedBox(height: 12),
                OutlinedButton(
                  onPressed: _busy ? null : () => _cancel(mine),
                  child: Text(s.cancel),
                ),
              ],
            ],
          ),
        ),
      ),
    ];
  }
}

class _Row extends StatelessWidget {
  const _Row({required this.icon, required this.label, required this.value});

  final IconData icon;
  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(icon, size: 18, color: theme.colorScheme.primary.withValues(alpha: 0.88)),
        const SizedBox(width: 10),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                label,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: theme.colorScheme.onSurface.withValues(alpha: 0.58),
                ),
              ),
              if (value.isNotEmpty) ...[
                const SizedBox(height: 3),
                Text(value, style: theme.textTheme.bodyMedium?.copyWith(fontWeight: FontWeight.w500)),
              ],
            ],
          ),
        ),
      ],
    );
  }
}

class _Screenshot extends StatefulWidget {
  const _Screenshot({required this.load, required this.failed});

  final Future<Uint8List> Function() load;
  final String failed;

  @override
  State<_Screenshot> createState() => _ScreenshotState();
}

class _ScreenshotState extends State<_Screenshot> {
  late final Future<Uint8List?> _bytes = widget.load().then<Uint8List?>((b) => b).catchError((_) => null);

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<Uint8List?>(
      future: _bytes,
      builder: (context, snap) {
        if (snap.connectionState != ConnectionState.done) {
          return const Center(
            child: Padding(
              padding: EdgeInsets.all(16),
              child: SizedBox(width: 24, height: 24, child: CircularProgressIndicator(strokeWidth: 2)),
            ),
          );
        }
        final bytes = snap.data;
        if (bytes == null || bytes.isEmpty) {
          return Text(
            widget.failed,
            style: TextStyle(color: Theme.of(context).colorScheme.error),
          );
        }
        return ClipRRect(
          borderRadius: BorderRadius.circular(8),
          child: Image.memory(bytes, fit: BoxFit.fitWidth, gaplessPlayback: true),
        );
      },
    );
  }
}

/// Unsent input per target, kept for a day so reopening the sheet restores it.
class _Draft {
  const _Draft(this.reason, this.details, this.shot, this.shotName, this.savedAt);

  final String reason;
  final String details;
  final Uint8List? shot;
  final String? shotName;
  final DateTime savedAt;
}

class _Drafts {
  static final Map<String, _Draft> _byKey = {};
  static const _ttl = Duration(hours: 24);

  static _Draft? take(String key) {
    final now = DateTime.now();
    _byKey.removeWhere((_, d) => now.difference(d.savedAt) > _ttl);
    return _byKey[key];
  }

  static void put(String key, _Draft draft) => _byKey[key] = draft;

  static void remove(String key) => _byKey.remove(key);
}
