import 'dart:async';

import 'package:flutter/material.dart';

import '../account_controller.dart';
import '../account_error_message.dart';
import '../sign_in_method.dart';
import 'sign_in_parts.dart';
import 'sign_in_strings.dart';

/// Builds a slot under a tab (e.g. a debug quick login); [signUp] says which tab.
typedef SignInSlotBuilder = Widget Function(BuildContext context, SignInViewState view, bool signUp);

/// The sign-in screen (../../SPEC.md, Sign-in screen), the same in every app:
/// a Sign in and a Sign up tab with email and password, Google and Apple
/// side by side, and forgot password in a dialog,
/// all on [account]. The tabs and the form stay where they are when the
/// keyboard comes up: the header above them gets smaller to make the room.
///
/// Colours and text styles come from the app's [Theme]; texts from [strings];
/// the app's logo goes in [header]. Errors and notices go to [onError] and
/// [onNotice] (the app's toasts or snackbars; default a snackbar). Cancelling
/// Google or Apple shows nothing.
class SignInView extends StatefulWidget {
  const SignInView({
    super.key,
    required this.account,
    this.strings = const SignInStrings(),
    this.saveUsername,
    this.busy = false,
    this.onError,
    this.onNotice,
    this.errorMessage,
    this.onSignedIn,
    this.header,
    this.footer,
    this.maxWidth = 500,
  });

  final AccountController account;
  final SignInStrings strings;

  /// Saves the username chosen on the Sign up tab, once the new account is
  /// signed in (the app's profile endpoint, e.g. `PATCH /auth/update-profile`).
  /// Throwing shows its error; the account stays, with the username the
  /// backend made up. Null hides the Username field.
  final Future<void> Function(String username)? saveUsername;

  /// The app is busy too (e.g. loading the user after sign-in).
  final bool busy;
  final void Function(String message)? onError;
  final void Function(String message)? onNotice;

  /// One readable line for a failure; default [accountErrorMessage].
  final String Function(Object error)? errorMessage;

  /// After a sign-in or sign-up that went through (not a cancelled sheet).
  final VoidCallback? onSignedIn;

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
  SignInMethod? _running;
  bool _google = false;
  bool _apple = false;

  SignInStrings get _s => widget.strings;

  @override
  void initState() {
    super.initState();
    _tabs = TabController(length: 2, vsync: this)..addListener(_changed);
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
    for (final c in [email, password, newEmail, newPassword, username]) {
      c.dispose();
    }
    super.dispose();
  }

  /// The method being signed in with, by this screen or the controller.
  SignInMethod? get _busyWith => _running ?? widget.account.busy;

  bool get isBusy => _busyWith != null || widget.busy;

  /// Shows the Sign up tab.
  void showSignUp() => _tabs.animateTo(1);

  /// Shows the Sign in tab.
  void showSignIn() => _tabs.animateTo(0);

  /// Fills the fields of the tab that is showing (e.g. a debug test account).
  void fill({String? email, String? password, String? username}) {
    final signUp = _tabs.index == 1;
    if (email != null) (signUp ? newEmail : this.email).text = email;
    if (password != null) (signUp ? newPassword : this.password).text = password;
    if (username != null) this.username.text = username;
  }

  void _error(Object error) {
    final message =
        widget.errorMessage?.call(error) ?? accountErrorMessage(error, failed: _s.failed, offline: _s.offline);
    _say(message, error: true);
  }

  /// The app's handler gets the message even once this screen is gone (a
  /// sign-up replaces it with the signed-in screen before the username is
  /// saved); the default snackbar needs the screen.
  void _say(String message, {required bool error}) {
    final handler = error ? widget.onError : widget.onNotice;
    if (handler != null) {
      handler(message);
    } else if (mounted) {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(SnackBar(content: Text(message)));
    }
  }

  /// Runs one sign-in action with [method]; [action] returns false for a
  /// cancelled sheet.
  Future<void> _run(SignInMethod method, Future<bool> Function() action) async {
    if (isBusy) return;
    FocusScope.of(context).unfocus();
    setState(() => _running = method);
    try {
      final signedIn = await action();
      if (signedIn) widget.onSignedIn?.call();
    } catch (error) {
      _error(error);
    } finally {
      if (mounted) setState(() => _running = null);
    }
  }

  /// Signs in with the email and password typed on the Sign in tab.
  Future<void> signIn() async {
    final address = email.text.trim();
    if (address.isEmpty || password.text.isEmpty) {
      _say(_s.fillAllFields, error: true);
      return;
    }
    await _run(SignInMethod.password, () async {
      await widget.account.signInWithEmail(address, password.text);
      return true;
    });
  }

  /// Creates an account with what is typed on the Sign up tab.
  Future<void> createAccount() async {
    final address = newEmail.text.trim();
    final name = username.text.trim();
    final save = widget.saveUsername;
    if (address.isEmpty || newPassword.text.isEmpty || (save != null && name.isEmpty)) {
      _say(_s.fillAllFields, error: true);
      return;
    }
    if (save != null && name.length < _s.usernameMinLength) {
      _say(_s.usernameTooShort.replaceAll('{min}', '${_s.usernameMinLength}'), error: true);
      return;
    }
    await _run(SignInMethod.password, () async {
      final created =
          await widget.account.createAccount(address, newPassword.text, displayName: save == null ? null : name);
      // An existing account signed in instead keeps its own username.
      if (created && save != null) {
        try {
          await save(name);
        } catch (error) {
          // Signed in already; the username can be changed in Profile.
          _error(error);
        }
      }
      return true;
    });
  }

  Future<void> _withProvider(SignInMethod method) => _run(method, () => widget.account.signInWith(method));

  Future<void> _forgotPassword() async {
    final typed = await showDialog<String>(
      context: context,
      builder: (_) => ResetPasswordDialog(strings: _s, initialEmail: email.text.trim()),
    );
    if (typed == null || !mounted) return;
    final address = typed.trim();
    if (address.isEmpty) {
      _say(_s.enterEmailFirst, error: true);
      return;
    }
    await _run(SignInMethod.password, () async {
      await widget.account.sendPasswordReset(address);
      _say(_s.resetSent, error: false);
      return false;
    });
  }

  /// A tab's title and its card with the fields and the button.
  Widget _form({required bool signUp}) {
    final busy = isBusy;
    final emailBusy = _busyWith == SignInMethod.password;
    return Column(
      key: ValueKey(signUp),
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
                  showUsername: widget.saveUsername != null,
                  email: newEmail,
                  password: newPassword,
                  username: username,
                  busy: busy,
                  spinning: emailBusy,
                  onSubmit: createAccount,
                )
              : EmailSignInForm(
                  strings: _s,
                  email: email,
                  password: password,
                  busy: busy,
                  spinning: emailBusy,
                  onSubmit: signIn,
                  onForgotPassword: _forgotPassword,
                ),
        ),
      ],
    );
  }

  /// What is under a tab's card: Google and Apple, the link to the other tab, the app's footer.
  Widget _rest({required bool signUp}) {
    final busy = isBusy;
    final social = SocialSignIn(
      strings: _s,
      busy: busy,
      busyWith: _busyWith,
      onGoogle: _google ? () => _withProvider(SignInMethod.google) : null,
      onApple: _apple ? () => _withProvider(SignInMethod.apple) : null,
    );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const SizedBox(height: 12),
        if (social.hasButtons) ...[
          OrDivider(text: _s.orContinueWith),
          const SizedBox(height: 12),
          social,
          const SizedBox(height: 12),
        ],
        Center(
          child: MutedTextButton(
            text: signUp ? _s.haveAccount : _s.noAccount,
            onPressed: signUp ? showSignIn : showSignUp,
          ),
        ),
        if (widget.footer != null) widget.footer!(context, this, signUp),
        const SizedBox(height: 16),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onTap: () => FocusScope.of(context).unfocus(),
      child: Center(
        child: ConstrainedBox(
          constraints: BoxConstraints(maxWidth: widget.maxWidth),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 24),
            // The screen gets lower as the keyboard comes up. The tabs and the form keep their
            // size and place under the header, which takes the room they leave: it gets smaller
            // with the keyboard. What is under the form is what the keyboard covers first.
            child: CustomMultiChildLayout(
              delegate: _FormStays(),
              children: [
                LayoutId(
                  id: _Part.header,
                  child: widget.header == null ? const SizedBox.shrink() : _ShrinkingHeader(child: widget.header!),
                ),
                LayoutId(
                  id: _Part.form,
                  child: SingleChildScrollView(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        const SizedBox(height: 12),
                        TabBar(
                          controller: _tabs,
                          tabs: [Tab(text: _s.signIn), Tab(text: _s.signUp)],
                          labelStyle: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                        ),
                        const SizedBox(height: 6),
                        AnimatedSwitcher(
                          duration: const Duration(milliseconds: 180),
                          layoutBuilder: (current, previous) => Stack(
                            alignment: Alignment.topCenter,
                            children: [...previous, if (current != null) current],
                          ),
                          child: _form(signUp: _tabs.index == 1),
                        ),
                      ],
                    ),
                  ),
                ),
                LayoutId(
                  id: _Part.rest,
                  child: SingleChildScrollView(child: _rest(signUp: _tabs.index == 1)),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

enum _Part { header, form, rest }

/// The form first, as tall as it is (it scrolls only on a screen too low for it). The header
/// above it keeps [_headerAtLeast] of what is left, the rest under the form takes what it needs
/// of the remainder (and scrolls in less), and the header gets what is then over.
class _FormStays extends MultiChildLayoutDelegate {
  /// What the header keeps while the keyboard is up, room allowing.
  static const _headerAtLeast = 84.0;

  @override
  void performLayout(Size size) {
    BoxConstraints upTo(double height) =>
        BoxConstraints(minWidth: size.width, maxWidth: size.width, maxHeight: height < 0 ? 0 : height);
    final form = layoutChild(_Part.form, upTo(size.height));
    final room = size.height - form.height;
    final kept = room < _headerAtLeast ? room : _headerAtLeast;
    final rest = layoutChild(_Part.rest, upTo(room - kept));
    final header = layoutChild(_Part.header, upTo(room - rest.height));
    positionChild(_Part.header, Offset.zero);
    positionChild(_Part.form, Offset(0, header.height));
    positionChild(_Part.rest, Offset(0, header.height + form.height));
  }

  @override
  bool shouldRelayout(_FormStays oldDelegate) => false;
}

/// The header at its own size while there is room, scaled down in less, fading out as it gets
/// too small to read.
class _ShrinkingHeader extends StatelessWidget {
  const _ShrinkingHeader({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) => Opacity(
        opacity: ((constraints.maxHeight - 24) / 48).clamp(0.0, 1.0),
        child: FittedBox(fit: BoxFit.scaleDown, child: child),
      ),
    );
  }
}
