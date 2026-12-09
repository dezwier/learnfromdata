import 'dart:async';

import 'package:flutter/material.dart';

import '../account_error_message.dart';
import '../avatar/avatars.dart';
import 'account_strings.dart';
import 'profile_tab.dart';

/// The Profile tab's data and its Save, for [AccountSettingsSheet].
class ProfileSettings {
  const ProfileSettings({
    required this.username,
    this.fullName,
    this.avatar,
    this.avatarSeed = '',
    required this.isUsernameAvailable,
    required this.save,
    this.extraFields = const [],
    this.usernameMinLength = 3,
    this.usernameMaxLength = 30,
    this.fullNameMaxLength = 100,
  });

  /// The current username and full name.
  final String username;
  final String? fullName;

  /// The chosen avatar id ([Avatars.ids]), null when the user never picked one.
  final String? avatar;

  /// The user's id: who never picked an avatar shows [Avatars.fallbackFor] it.
  final Object avatarSeed;

  /// The app's availability check (e.g. `AccountApi.usernameAvailable`);
  /// runs 500 ms after the username stops changing.
  final Future<bool> Function(String username) isUsernameAvailable;

  /// Saves the tab; [username] and [avatar] are null when they did not change,
  /// [fullName] is trimmed (possibly empty). Throws to show an error under the form.
  final Future<void> Function({String? username, required String fullName, String? avatar}) save;

  /// Under the name (e.g. location, bio); the app saves them in [save].
  final List<Widget> extraFields;
  final int usernameMinLength;
  final int usernameMaxLength;
  final int fullNameMaxLength;
}

/// A tab an app adds after App, Profile and Account (e.g. Integrations).
class SettingsSheetTab {
  const SettingsSheetTab(this.label, this.child);

  final String label;
  final Widget child;
}

/// The settings sheet (../../SPEC.md, Settings sheet): a title with a close
/// button, then the tabs App, Profile and Account, and the app's own.
///
/// The App tab ([appTab]) and the Account tab ([accountTab], an [AccountTab])
/// come from the app. The Profile tab is [ProfileTab] with a username check as
/// you type and one Save at the bottom (shown on that tab only), which calls
/// [ProfileSettings.save] and closes the sheet.
///
/// Put it in a bottom sheet; it takes the height it is given, else 90% of the
/// screen.
class AccountSettingsSheet extends StatefulWidget {
  const AccountSettingsSheet({
    super.key,
    required this.appTab,
    required this.profile,
    required this.accountTab,
    this.extraTabs = const [],
    this.strings = const AccountStrings(),
    this.onMessage,
    this.errorMessage,
    this.initialTab = 0,
  });

  final Widget appTab;
  final ProfileSettings profile;
  final Widget accountTab;
  final List<SettingsSheetTab> extraTabs;
  final AccountStrings strings;

  /// "Profile saved", the app's way (toast, snackbar). Default: a snackbar.
  final void Function(String message, {required bool error})? onMessage;

  /// One readable line for a failed save or check; default [accountErrorMessage].
  final String Function(Object error)? errorMessage;

  /// 0 App, 1 Profile, 2 Account, then [extraTabs].
  final int initialTab;

  static const profileTabIndex = 1;

  @override
  State<AccountSettingsSheet> createState() => AccountSettingsSheetState();
}

class AccountSettingsSheetState extends State<AccountSettingsSheet> with SingleTickerProviderStateMixin {
  late final TabController _tabs;
  late final TextEditingController _username;
  late final TextEditingController _fullName;
  Timer? _check;
  bool _checking = false;
  bool? _available;
  String? _usernameError;
  bool _saving = false;
  String? _saveError;
  String? _avatar;

  AccountStrings get _s => widget.strings;
  ProfileSettings get _p => widget.profile;

  @override
  void initState() {
    super.initState();
    _tabs = TabController(
      length: 3 + widget.extraTabs.length,
      vsync: this,
      initialIndex: widget.initialTab,
    );
    _tabs.addListener(() {
      if (!_tabs.indexIsChanging) setState(() {});
    });
    _username = TextEditingController(text: _p.username);
    _fullName = TextEditingController(text: _p.fullName ?? '');
    _avatar = _p.avatar;
  }

  @override
  void dispose() {
    _check?.cancel();
    _tabs.dispose();
    _username.dispose();
    _fullName.dispose();
    super.dispose();
  }

  String _message(Object error, {String? failed}) =>
      widget.errorMessage?.call(error) ??
      accountErrorMessage(error, failed: failed ?? _s.failed, offline: _s.offline);

  void _onUsernameChanged(String value) {
    final username = value.trim();
    _check?.cancel();
    if (username == _p.username || username.length < _p.usernameMinLength) {
      setState(() {
        _available = username == _p.username ? true : null;
        _usernameError = null;
        _checking = false;
      });
      return;
    }
    setState(() {
      _checking = true;
      _available = null;
      _usernameError = null;
    });
    _check = Timer(const Duration(milliseconds: 500), () => _checkUsername(username));
  }

  Future<void> _checkUsername(String username) async {
    bool? available;
    String? error;
    try {
      available = await _p.isUsernameAvailable(username);
      if (!available) error = _s.usernameTaken;
    } catch (e) {
      available = false;
      error = _message(e, failed: _s.usernameCheckFailed);
    }
    // A newer check applies once the field has changed again.
    if (!mounted || _username.text.trim() != username) return;
    setState(() {
      _checking = false;
      _available = available;
      _usernameError = error;
    });
  }

  /// The username's problem before saving, or null when it can be saved.
  String? _usernameProblem() {
    final username = _username.text.trim();
    if (username.isEmpty) return _s.usernameRequired;
    if (username.length < _p.usernameMinLength) {
      return fillIn(_s.usernameTooShort, {'min': '${_p.usernameMinLength}'});
    }
    if (username.length > _p.usernameMaxLength) {
      return fillIn(_s.usernameTooLong, {'max': '${_p.usernameMaxLength}'});
    }
    if (username == _p.username) return null;
    if (_checking || _available == null) return _s.usernameChecking;
    if (_available != true) return _usernameError ?? _s.usernameTaken;
    return null;
  }

  Future<void> _save() async {
    final problem = _usernameProblem();
    if (problem != null) {
      setState(() => _saveError = problem);
      return;
    }
    final username = _username.text.trim();
    setState(() {
      _saving = true;
      _saveError = null;
    });
    try {
      await _p.save(
        username: username == _p.username ? null : username,
        fullName: _fullName.text.trim(),
        avatar: _avatar == _p.avatar ? null : _avatar,
      );
    } catch (error) {
      if (mounted) setState(() => _saveError = _message(error));
      return;
    } finally {
      if (mounted) setState(() => _saving = false);
    }
    if (!mounted) return;
    final onMessage = widget.onMessage;
    if (onMessage != null) {
      onMessage(_s.profileSaved, error: false);
    } else {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(_s.profileSaved)));
    }
    Navigator.of(context).pop();
  }

  Widget? _usernameSuffix() {
    if (_checking) {
      return const Padding(
        padding: EdgeInsets.all(12),
        child: SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2)),
      );
    }
    return switch (_available) {
      true => const Icon(Icons.check_circle, color: Colors.green),
      false => const Icon(Icons.cancel, color: Colors.red),
      null => null,
    };
  }

  Widget _saveBar(ColorScheme scheme) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (_saveError != null)
            Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Text(_saveError!, style: TextStyle(color: scheme.error)),
            ),
          Row(
            children: [
              Expanded(
                child: OutlinedButton(
                  onPressed: _saving ? null : () => Navigator.of(context).pop(),
                  child: Text(_s.cancel),
                ),
              ),
              const SizedBox(width: 16),
              Expanded(
                child: ElevatedButton(
                  onPressed: _saving ? null : _save,
                  child: _saving
                      ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2))
                      : Text(_s.save),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return LayoutBuilder(
      builder: (context, constraints) {
        final height =
            constraints.maxHeight.isFinite ? constraints.maxHeight : MediaQuery.sizeOf(context).height * 0.9;
        return SizedBox(
          height: height,
          child: Material(
            color: scheme.surface,
            borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
            clipBehavior: Clip.antiAlias,
            child: Column(
              children: [
                Container(
                  margin: const EdgeInsets.only(top: 12),
                  width: 40,
                  height: 4,
                  decoration: BoxDecoration(
                    color: scheme.onSurface.withValues(alpha: 0.3),
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 12, 8, 0),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          _s.settings,
                          style: theme.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.bold),
                        ),
                      ),
                      IconButton(
                        icon: const Icon(Icons.close),
                        tooltip: MaterialLocalizations.of(context).closeButtonTooltip,
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints(),
                        onPressed: () => Navigator.of(context).pop(),
                      ),
                    ],
                  ),
                ),
                TabBar(
                  controller: _tabs,
                  labelColor: scheme.primary,
                  unselectedLabelColor: scheme.onSurface.withValues(alpha: 0.6),
                  isScrollable: widget.extraTabs.length > 1,
                  tabs: [
                    Tab(text: _s.appTab),
                    Tab(text: _s.profileTab),
                    Tab(text: _s.accountTab),
                    for (final tab in widget.extraTabs) Tab(text: tab.label),
                  ],
                ),
                Expanded(
                  child: TabBarView(
                    controller: _tabs,
                    children: [
                      widget.appTab,
                      GestureDetector(
                        behavior: HitTestBehavior.translucent,
                        onTap: () => FocusScope.of(context).unfocus(),
                        child: ProfileTab(
                          avatar: _avatar,
                          avatarSeed: _p.avatarSeed,
                          onAvatarChanged: (id) => setState(() => _avatar = id),
                          usernameController: _username,
                          fullNameController: _fullName,
                          usernameError: _usernameError,
                          usernameSuffix: _usernameSuffix(),
                          onUsernameChanged: _onUsernameChanged,
                          extraFields: _p.extraFields,
                          fullNameMaxLength: _p.fullNameMaxLength,
                          strings: _s,
                        ),
                      ),
                      widget.accountTab,
                      for (final tab in widget.extraTabs) tab.child,
                    ],
                  ),
                ),
                if (_tabs.index == AccountSettingsSheet.profileTabIndex) _saveBar(scheme),
              ],
            ),
          ),
        );
      },
    );
  }
}
