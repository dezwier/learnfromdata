import 'dart:async';

import 'package:flutter/material.dart';

import '../account_controller.dart';
import '../account_error_message.dart';
import '../sign_in_method.dart';
import 'sign_in_parts.dart';
import 'sign_in_strings.dart';

/// The fields of the Sign up tab besides email and password.
enum SignUpField { fullName, username }

/// How the Google and Apple buttons look.
enum SocialButtons {
  /// Outlined Google and Apple buttons side by side (Talivo).
  row,

  /// Apple's own black or white button, Google's outlined one under it (Mesozoica).
  stacked,
}

/// What a person typed on the Sign up tab.
class SignUpDetails {
  const SignUpDetails({required this.email, this.username, this.fullName});

  final String email;

  /// Null when the field is not shown or was left empty.
  final String? username;
  final String? fullName;
}

/// Builds a slot under a tab (e.g. a debug quick login); [signUp] says which tab.
typedef SignInSlotBuilder = Widget Function(BuildContext context, SignInViewState view, bool signUp);

/// The sign-in screen (../../SPEC.md, Sign-in screen): a Sign in and a Sign up
/// tab with email and password, Google and Apple, and forgot password, all on
/// [account].
///
/// Colours and text styles come from the app's [Theme]; texts from [strings].
/// Errors and notices go to [onError] and [onNotice] (the app's toasts or
/// snackbars; default a snackbar). Cancelling Google or Apple shows nothing.
class SignInView extends StatefulWidget {
  const SignInView({
    super.key,
    required this.account,
    this.strings = const SignInStrings(),
    this.signUpFields = const {SignUpField.username},
    this.socialButtons = SocialButtons.row,
    this.resetWithDialog = true,
    this.busy = false,
    this.onError,
    this.onNotice,
    this.errorMessage,
    this.onSignedIn,
    this.onAccountCreated,
    this.header,
    this.footer,
    this.maxWidth = 500,
  });

  final AccountController account;
  final SignInStrings strings;

  /// Shown on the Sign up tab above email and password, in the order of [SignUpField].
  final Set<SignUpField> signUpFields;
  final SocialButtons socialButtons;

  /// Forgot password asks for the email in a dialog (prefilled); false: it
  /// uses the email field and asks to fill it first.
  final bool resetWithDialog;

  /// The app is busy too (e.g. loading the user after sign-in).
  final bool busy;
  final void Function(String message)? onError;
  final void Function(String message)? onNotice;

  /// One readable line for a failure; default [accountErrorMessage].
  final String Function(Object error)? errorMessage;

  /// After a sign-in or sign-up that went through (not a cancelled sheet).
  final VoidCallback? onSignedIn;

  /// After an email account was created and signed in, with what was typed
  /// (e.g. save the chosen username). Throwing shows its error.
  final Future<void> Function(SignUpDetails details)? onAccountCreated;

  /// Above the tabs (e.g. the app's logo).
  final Widget? header;

  /// Under each tab's content (e.g. a debug quick login).
  final SignInSlotBuilder? footer;
  final double maxWidth;

  @override
  State<SignInView> createState() => SignInViewState();
}

class SignInViewState extends State<SignInView> with SingleTickerProviderStateMixin {
  late final TabController _tabs;
  final email = TextEditingController();
  final password = TextEditingController();
  final newEmail = TextEditingController();
  final newPassword = TextEditingController();
  final username = TextEditingController();
  final fullName = TextEditingController();
  bool _running = false;
  bool _google = false;
  bool _apple = false;

  SignInStrings get _s => widget.strings;

  @override
  void initState() {
    super.initState();
    _tabs = TabController(length: 2, vsync: this);
    widget.account.addListener(_changed);
    _loadMethods();
  }

  Future<void> _loadMethods() async {
    final google = await widget.account.isAvailable(SignInMethod.google);
    final apple = await widget.account.isAvailable(SignInMethod.apple);
    if (mounted) {
      setState(() {
        _google = google;
        _apple = apple;
      });
    }
  }

  void _changed() {
    if (mounted) setState(() {});
  }

  @override
  void didUpdateWidget(SignInView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.account != widget.account) {
      oldWidget.account.removeListener(_changed);
      widget.account.addListener(_changed);
      _loadMethods();
    }
  }

  @override
  void dispose() {
    widget.account.removeListener(_changed);
    _tabs.dispose();
    for (final c in [email, password, newEmail, newPassword, username, fullName]) {
      c.dispose();
    }
    super.dispose();
  }

  bool get isBusy => _running || widget.busy || widget.account.busy != null;

  /// Shows the Sign up tab.
  void showSignUp() => _tabs.animateTo(1);

  /// Shows the Sign in tab.
  void showSignIn() => _tabs.animateTo(0);

  /// Fills the fields of the tab that is showing (e.g. a debug test account).
  void fill({String? email, String? password, String? username, String? fullName}) {
    final signUp = _tabs.index == 1;
    if (email != null) (signUp ? newEmail : this.email).text = email;
    if (password != null) (signUp ? newPassword : this.password).text = password;
    if (username != null) this.username.text = username;
    if (fullName != null) this.fullName.text = fullName;
  }

  void _error(Object error) {
    final message = widget.errorMessage?.call(error) ??
        accountErrorMessage(error, failed: _s.failed, offline: _s.offline);
    _say(message, error: true);
  }

  void _say(String message, {required bool error}) {
    if (!mounted) return;
    final handler = error ? widget.onError : widget.onNotice;
    if (handler != null) {
      handler(message);
    } else {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(message)));
    }
  }

  /// Runs one sign-in action; [action] returns false for a cancelled sheet.
  Future<void> _run(Future<bool> Function() action) async {
    if (isBusy) return;
    setState(() => _running = true);
    try {
      final signedIn = await action();
      if (signedIn) widget.onSignedIn?.call();
    } catch (error) {
      _error(error);
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  /// Signs in with the email and password typed on the Sign in tab.
  Future<void> signIn() async {
    final address = email.text.trim();
    if (address.isEmpty || password.text.isEmpty) {
      _say(_s.fillAllFields, error: true);
      return;
    }
    await _run(() async {
      await widget.account.signInWithEmail(address, password.text);
      return true;
    });
  }

  Future<void> _createAccount() async {
    final address = newEmail.text.trim();
    final name = username.text.trim();
    final full = fullName.text.trim();
    final needsName = widget.signUpFields.contains(SignUpField.username);
    if (address.isEmpty || newPassword.text.isEmpty || (needsName && name.isEmpty)) {
      _say(_s.fillAllFields, error: true);
      return;
    }
    await _run(() async {
      await widget.account.createAccount(
        address,
        newPassword.text,
        displayName: full.isNotEmpty ? full : (name.isNotEmpty ? name : null),
      );
      await widget.onAccountCreated?.call(SignUpDetails(
        email: address,
        username: name.isEmpty ? null : name,
        fullName: full.isEmpty ? null : full,
      ));
      return true;
    });
  }

  Future<void> _withProvider(SignInMethod method) => _run(() => widget.account.signInWith(method));

  Future<void> _forgotPassword() async {
    var address = email.text.trim();
    if (widget.resetWithDialog) {
      final typed = await showDialog<String>(
        context: context,
        builder: (_) => ResetPasswordDialog(strings: _s, initialEmail: address),
      );
      if (typed == null || !mounted) return;
      address = typed.trim();
    }
    if (address.isEmpty) {
      _say(_s.enterEmailFirst, error: true);
      return;
    }
    await _run(() async {
      await widget.account.sendPasswordReset(address);
      _say(_s.resetSent, error: false);
      return false;
    });
  }

  Widget _tab({required bool signUp}) {
    final social = SocialSignIn(
      style: widget.socialButtons,
      strings: _s,
      signUp: signUp,
      busy: isBusy,
      onGoogle: _google ? () => _withProvider(SignInMethod.google) : null,
      onApple: _apple ? () => _withProvider(SignInMethod.apple) : null,
    );
    return SingleChildScrollView(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const SizedBox(height: 6),
          Text(
            signUp ? _s.createAnAccount : _s.welcomeBack,
            style: Theme.of(context).textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                  color: Theme.of(context).colorScheme.onSurface,
                ),
          ),
          const SizedBox(height: 12),
          SignInCard(
            child: signUp
                ? SignUpForm(
                    strings: _s,
                    fields: widget.signUpFields,
                    email: newEmail,
                    password: newPassword,
                    username: username,
                    fullName: fullName,
                    busy: isBusy,
                    onSubmit: _createAccount,
                  )
                : EmailSignInForm(
                    strings: _s,
                    email: email,
                    password: password,
                    busy: isBusy,
                    onSubmit: signIn,
                    onForgotPassword: _forgotPassword,
                  ),
          ),
          if (social.hasButtons) ...[
            const SizedBox(height: 12),
            OrDivider(text: _s.orContinueWith),
            const SizedBox(height: 12),
            social,
          ],
          const SizedBox(height: 12),
          Center(
            child: MutedTextButton(
              text: signUp ? _s.haveAccount : _s.noAccount,
              onPressed: signUp ? showSignIn : showSignUp,
            ),
          ),
          if (widget.footer != null) widget.footer!(context, this, signUp),
          const SizedBox(height: 16),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onTap: () {
        final scope = FocusScope.of(context);
        if (!scope.hasPrimaryFocus) scope.unfocus();
      },
      child: Center(
        child: ConstrainedBox(
          constraints: BoxConstraints(maxWidth: widget.maxWidth),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                if (widget.header != null) widget.header!,
                const SizedBox(height: 12),
                TabBar(
                  controller: _tabs,
                  tabs: [Tab(text: _s.signIn), Tab(text: _s.signUp)],
                  labelStyle: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 6),
                Expanded(
                  child: TabBarView(
                    controller: _tabs,
                    children: [_tab(signUp: false), _tab(signUp: true)],
                  ),
                ),
                const SizedBox(height: 24),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
