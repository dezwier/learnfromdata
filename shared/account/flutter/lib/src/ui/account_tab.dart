import 'dart:async';

import 'package:flutter/material.dart';
import 'package:lfd_settings/lfd_settings.dart';

import '../account_controller.dart';
import '../account_error_message.dart';
import '../account_exception.dart';
import '../sign_in_method.dart';
import 'account_strings.dart';

/// The Account tab of an app's settings: email, password, sign-in methods,
/// and deleting the data or the account (see ../../SPEC.md).
///
/// Each section has its own button and runs on its own; one action at a time.
class AccountTab extends StatefulWidget {
  const AccountTab({
    super.key,
    required this.account,
    required this.deleteDataBody,
    this.strings = const AccountStrings(),
    this.errorMessage,
    this.header,
    this.hideCredentialsUntilPassword = false,
    this.onDataDeleted,
    this.onAccountDeleted,
    this.onMessage,
    this.initialEmail,
    this.scrollController,
    this.padding = const EdgeInsets.fromLTRB(16, 0, 16, 24),
  });

  final AccountController account;

  /// What "Delete data" removes in this app (the account and profile stay).
  final String deleteDataBody;
  final AccountStrings strings;

  /// One readable line for a failure; default: [accountErrorMessage] (an
  /// [AccountException]'s or the API's message, else [AccountStrings.failed]).
  final String Function(Object error)? errorMessage;

  /// Shown above the sections (e.g. the subscription).
  final Widget? header;

  /// Hide email and password while the account has no password, until the
  /// user taps Add on the Password row (an Apple-only account sees neither).
  final bool hideCredentialsUntilPassword;

  /// After the data is deleted: clear the app's caches, reload.
  final FutureOr<void> Function()? onDataDeleted;

  /// After the account is deleted (the user is signed out by then). Default:
  /// close the route the tab is in.
  final VoidCallback? onAccountDeleted;

  /// Shows a notice or an error the app's way (toast, snackbar). Default: a
  /// line at the top of the tab.
  final void Function(String message, {required bool error})? onMessage;

  /// Email to show while the controller has none yet.
  final String? initialEmail;
  final ScrollController? scrollController;
  final EdgeInsets padding;

  @override
  State<AccountTab> createState() => _AccountTabState();
}

class _AccountTabState extends State<AccountTab> with AutomaticKeepAliveClientMixin {
  final _email = TextEditingController();
  final _emailPassword = TextEditingController();
  final _currentPassword = TextEditingController();
  final _newPassword = TextEditingController();
  final _confirmPassword = TextEditingController();
  final _newPasswordFocus = FocusNode();
  final _passwordKey = GlobalKey();
  Set<SignInMethod> _available = const {};
  bool _addingPassword = false;
  String? _running;
  String? _error;
  String? _notice;

  AccountController get _account => widget.account;
  AccountStrings get _s => widget.strings;

  @override
  void initState() {
    super.initState();
    _email.text = _account.email ?? widget.initialEmail ?? '';
    _loadAvailable();
  }

  /// A method shows when it can be used on this device or is already linked.
  Future<void> _loadAvailable() async {
    final available = <SignInMethod>{};
    for (final method in _account.methods) {
      try {
        if (await _account.isAvailable(method)) available.add(method);
      } catch (_) {}
    }
    if (mounted) setState(() => _available = available);
  }

  @override
  void dispose() {
    for (final c in [_email, _emailPassword, _currentPassword, _newPassword, _confirmPassword]) {
      c.dispose();
    }
    _newPasswordFocus.dispose();
    super.dispose();
  }

  String _message(Object error) {
    final custom = widget.errorMessage;
    if (custom != null) return custom(error);
    return accountErrorMessage(error, failed: _s.failed, offline: _s.offline);
  }

  void _show(String? message, {required bool error}) {
    if (message == null) return;
    final onMessage = widget.onMessage;
    if (onMessage != null) {
      onMessage(message, error: error);
    } else if (mounted) {
      setState(() => error ? _error = message : _notice = message);
    }
  }

  /// Runs one action at a time; [key] names it for its spinner.
  Future<void> _run(String key, Future<String?> Function() action) async {
    setState(() {
      _running = key;
      _error = null;
      _notice = null;
    });
    try {
      _show(await action(), error: false);
    } catch (error) {
      _show(_message(error), error: true);
    } finally {
      if (mounted) setState(() => _running = null);
    }
  }

  void _changeEmail() => _run('email', () async {
        final next = _email.text.trim();
        if (next.isEmpty || next == _account.email) return null;
        final sent = await _account.changeEmail(next, currentPassword: _emailPassword.text);
        _emailPassword.clear();
        return sent ? fillIn(_s.emailSent, {'email': next}) : null;
      });

  void _setPassword() => _run('password', () async {
        if (_newPassword.text != _confirmPassword.text) {
          throw AccountException(AccountError.weakPassword, _s.passwordsDiffer);
        }
        final adding = !_account.hasPassword;
        final done = await _account.setPassword(
          currentPassword: _currentPassword.text,
          newPassword: _newPassword.text,
        );
        if (!done) return null;
        _currentPassword.clear();
        _newPassword.clear();
        _confirmPassword.clear();
        return adding ? _s.passwordAdded : _s.passwordChanged;
      });

  /// Shows the password fields (when hidden) and puts the cursor in them.
  void _startAddingPassword() {
    setState(() => _addingPassword = true);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final target = _passwordKey.currentContext;
      if (target != null) {
        Scrollable.ensureVisible(target, duration: const Duration(milliseconds: 250), alignment: 0.1);
      }
      _newPasswordFocus.requestFocus();
    });
  }

  void _link(SignInMethod method) => _run(method.name, () async {
        final linked = await _account.link(method);
        return linked ? fillIn(_s.linkedNotice, {'method': method.label}) : null;
      });

  Future<void> _unlink(SignInMethod method) async {
    final values = {'method': method.label};
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(fillIn(_s.unlinkTitle, values)),
        content: Text(fillIn(_s.unlinkBody, values)),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: Text(_s.cancel)),
          TextButton(onPressed: () => Navigator.pop(context, true), child: Text(_s.unlink)),
        ],
      ),
    );
    if (ok != true || !mounted) return;
    await _run(method.name, () async {
      await _account.unlink(method);
      return fillIn(_s.unlinkedNotice, values);
    });
  }

  Future<void> _deleteData() async {
    final ok = await confirmTyped(
      context,
      title: _s.deleteDataTitle,
      body: widget.deleteDataBody,
      phrase: _s.deleteDataPhrase,
      strings: _s,
    );
    if (!ok || !mounted) return;
    await _run('data', () async {
      await _account.deleteData();
      await widget.onDataDeleted?.call();
      return _s.dataDeleted;
    });
  }

  Future<void> _deleteAccount() async {
    final ok = await confirmTyped(
      context,
      title: _s.deleteAccountTitle,
      body: _s.deleteAccountBody,
      phrase: _s.deleteAccountPhrase,
      strings: _s,
    );
    if (!ok || !mounted) return;
    final navigator = Navigator.of(context);
    setState(() {
      _running = 'account';
      _error = null;
      _notice = null;
    });
    try {
      await _account.deleteAccount();
      final done = widget.onAccountDeleted;
      if (done != null) {
        done();
      } else {
        await navigator.maybePop();
      }
    } catch (error) {
      if (mounted) setState(() => _running = null);
      _show(_message(error), error: true);
    }
  }

  /// Typed fields survive switching to another tab of the sheet and back.
  @override
  bool get wantKeepAlive => true;

  @override
  Widget build(BuildContext context) {
    super.build(context);
    return ListenableBuilder(listenable: _account, builder: (context, _) => _build(context));
  }

  Widget _build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final busy = _running != null;
    final hasPassword = _account.hasPassword;
    final showCredentials = hasPassword || !widget.hideCredentialsUntilPassword || _addingPassword;

    Widget heading(String text, {Color? color, Key? key}) => Padding(
          key: key,
          padding: const EdgeInsets.only(top: 24, bottom: 8),
          child: Text(
            text,
            style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.bold, color: color),
          ),
        );

    Widget field(
      TextEditingController controller,
      String label, {
      bool secret = false,
      TextInputType? type,
      FocusNode? focusNode,
    }) =>
        Padding(
          padding: const EdgeInsets.only(bottom: 12),
          child: TextField(
            controller: controller,
            focusNode: focusNode,
            obscureText: secret,
            keyboardType: type,
            autocorrect: false,
            decoration: SettingsFormStyles.fieldDecoration(context, labelText: label),
          ),
        );

    Widget action(String key, String label, VoidCallback onPressed) => Align(
          alignment: Alignment.centerRight,
          child: FilledButton.tonal(
            onPressed: busy ? null : onPressed,
            child: _running == key
                ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                : Text(label),
          ),
        );

    final methods = SignInMethod.values.where(
      (m) => _account.methods.contains(m) && (_account.linked.contains(m) || _available.contains(m)),
    );

    return ListView(
      controller: widget.scrollController,
      padding: widget.padding,
      children: [
        if (widget.header != null) widget.header!,
        if (_error != null)
          Padding(
            padding: const EdgeInsets.only(top: 16),
            child: Text(_error!, style: TextStyle(color: scheme.error)),
          ),
        if (_notice != null) Padding(padding: const EdgeInsets.only(top: 16), child: Text(_notice!)),
        if (showCredentials) ...[
          heading(_s.email),
          field(_email, _s.email, type: TextInputType.emailAddress),
          if (hasPassword) field(_emailPassword, _s.currentPassword, secret: true),
          action('email', _s.changeEmail, _changeEmail),
          heading(_s.password, key: _passwordKey),
          if (!hasPassword)
            Padding(
              padding: const EdgeInsets.only(bottom: 12),
              child: Text(_s.addPasswordHint, style: SettingsFormStyles.finePrintStyle(context)),
            ),
          if (hasPassword) field(_currentPassword, _s.currentPassword, secret: true),
          field(_newPassword, _s.newPassword, secret: true, focusNode: _newPasswordFocus),
          field(_confirmPassword, _s.confirmPassword, secret: true),
          action('password', hasPassword ? _s.changePassword : _s.addPassword, _setPassword),
        ],
        heading(_s.signInMethods),
        for (final method in methods)
          AccountMethodRow(
            method: method,
            linked: _account.linked.contains(method),
            canUnlink: _account.canUnlink(method),
            running: _running == method.name,
            enabled: !busy,
            strings: _s,
            onLink: method == SignInMethod.password ? _startAddingPassword : () => _link(method),
            onUnlink: () => _unlink(method),
          ),
        heading(_s.dangerZone, color: scheme.error),
        Row(
          children: [
            Expanded(
              child: OutlinedButton.icon(
                onPressed: busy ? null : _deleteData,
                icon: _running == 'data'
                    ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                    : const Icon(Icons.delete_sweep_outlined),
                label: Text(_s.deleteData),
                style: OutlinedButton.styleFrom(foregroundColor: scheme.error),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: FilledButton.icon(
                onPressed: busy ? null : _deleteAccount,
                icon: _running == 'account'
                    ? SizedBox(
                        width: 16,
                        height: 16,
                        child: CircularProgressIndicator(strokeWidth: 2, color: scheme.onError),
                      )
                    : const Icon(Icons.delete_forever_outlined),
                label: Text(_s.deleteAccount),
                style: FilledButton.styleFrom(backgroundColor: scheme.error, foregroundColor: scheme.onError),
              ),
            ),
          ],
        ),
      ],
    );
  }
}

/// One sign-in method: linked or not, and Link, Add, Unlink or "Only method".
class AccountMethodRow extends StatelessWidget {
  const AccountMethodRow({
    super.key,
    required this.method,
    required this.linked,
    required this.canUnlink,
    required this.onLink,
    required this.onUnlink,
    this.running = false,
    this.enabled = true,
    this.strings = const AccountStrings(),
  });

  final SignInMethod method;
  final bool linked;
  final bool canUnlink;
  final bool running;
  final bool enabled;
  final AccountStrings strings;

  /// For the password: show the password fields (it is added there).
  final VoidCallback onLink;
  final VoidCallback onUnlink;

  @override
  Widget build(BuildContext context) {
    final icon = switch (method) {
      SignInMethod.password => Icons.lock_outline,
      SignInMethod.google => Icons.g_mobiledata,
      SignInMethod.apple => Icons.apple,
    };
    final Widget trailing;
    if (running) {
      trailing = const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2));
    } else if (!linked) {
      trailing = TextButton(
        onPressed: enabled ? onLink : null,
        child: Text(method == SignInMethod.password ? strings.add : strings.link),
      );
    } else if (canUnlink) {
      trailing = TextButton(onPressed: enabled ? onUnlink : null, child: Text(strings.unlink));
    } else {
      trailing = Text(strings.onlyMethod, style: SettingsFormStyles.finePrintStyle(context));
    }
    return ListTile(
      contentPadding: EdgeInsets.zero,
      leading: Icon(icon),
      title: Text(method.label),
      subtitle: Text(linked ? strings.linkedStatus : strings.notLinkedStatus),
      trailing: trailing,
    );
  }
}

/// A dialog that only confirms once [phrase] is typed; true when confirmed.
Future<bool> confirmTyped(
  BuildContext context, {
  required String title,
  required String body,
  required String phrase,
  AccountStrings strings = const AccountStrings(),
}) async {
  final ok = await showDialog<bool>(
    context: context,
    builder: (_) => _TypedConfirmDialog(title: title, body: body, phrase: phrase, strings: strings),
  );
  return ok == true;
}

/// Owns its text controller, so the field outlives the closing animation.
class _TypedConfirmDialog extends StatefulWidget {
  const _TypedConfirmDialog({
    required this.title,
    required this.body,
    required this.phrase,
    required this.strings,
  });

  final String title;
  final String body;
  final String phrase;
  final AccountStrings strings;

  @override
  State<_TypedConfirmDialog> createState() => _TypedConfirmDialogState();
}

class _TypedConfirmDialogState extends State<_TypedConfirmDialog> {
  final _typed = TextEditingController();

  @override
  void dispose() {
    _typed.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.strings;
    return AlertDialog(
      title: Text(widget.title),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(widget.body),
            const SizedBox(height: 16),
            Text(fillIn(s.typeToConfirm, {'phrase': widget.phrase})),
            const SizedBox(height: 8),
            TextField(
              controller: _typed,
              autofocus: true,
              autocorrect: false,
              decoration: InputDecoration(hintText: widget.phrase, border: const OutlineInputBorder()),
              onChanged: (_) => setState(() {}),
            ),
          ],
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context, false), child: Text(s.cancel)),
        TextButton(
          onPressed: _typed.text.trim() == widget.phrase ? () => Navigator.pop(context, true) : null,
          child: Text(s.delete, style: TextStyle(color: Theme.of(context).colorScheme.error)),
        ),
      ],
    );
  }
}
