import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:sign_in_with_apple/sign_in_with_apple.dart';

import '../sign_in_method.dart';
import 'sign_in_strings.dart';

// The pieces of [SignInView]; not exported.

/// The bordered card around a tab's form.
class SignInCard extends StatelessWidget {
  const SignInCard({super.key, required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Card(
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(10),
        side: BorderSide(color: Theme.of(context).colorScheme.outline.withValues(alpha: 0.2)),
      ),
      child: Padding(padding: const EdgeInsets.all(14), child: child),
    );
  }
}

InputDecoration _decoration(BuildContext context, String label, String hint, IconData icon) {
  final scheme = Theme.of(context).colorScheme;
  final light = Theme.of(context).brightness == Brightness.light;
  final border = OutlineInputBorder(
    borderRadius: BorderRadius.circular(8),
    borderSide: BorderSide(color: scheme.outline.withValues(alpha: light ? 0.3 : 0.5)),
  );
  return InputDecoration(
    labelText: label,
    hintText: hint,
    border: border,
    enabledBorder: border,
    focusedBorder: OutlineInputBorder(
      borderRadius: BorderRadius.circular(8),
      borderSide: BorderSide(color: scheme.primary, width: 2),
    ),
    filled: true,
    fillColor: scheme.surface,
    prefixIcon: Icon(icon, color: scheme.primary),
    contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
  );
}

Widget _field(
  BuildContext context, {
  required TextEditingController controller,
  required String label,
  required String hint,
  required IconData icon,
  required bool busy,
  bool password = false,
  bool next = false,
  TextInputType? keyboard,
  String? autofill,
  VoidCallback? onSubmit,
}) {
  return TextField(
    controller: controller,
    decoration: _decoration(context, label, hint, icon),
    keyboardType: keyboard,
    obscureText: password,
    autocorrect: false,
    enableSuggestions: !password && keyboard != TextInputType.emailAddress,
    autofillHints: autofill == null ? null : [autofill],
    textInputAction: next ? TextInputAction.next : TextInputAction.done,
    enabled: !busy,
    style: Theme.of(context).textTheme.bodyLarge,
    onSubmitted: onSubmit == null ? null : (_) => onSubmit(),
  );
}

/// The filled button of a form.
class PrimaryButton extends StatelessWidget {
  const PrimaryButton({
    super.key,
    required this.label,
    required this.busy,
    required this.onPressed,
    this.spinning = false,
  });

  final String label;

  /// Disabled while anything runs; the spinner only while [spinning].
  final bool busy;
  final bool spinning;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return SizedBox(
      height: 42,
      child: ElevatedButton(
        onPressed: busy ? null : onPressed,
        style: ElevatedButton.styleFrom(
          elevation: 0,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
          backgroundColor: scheme.primary,
          foregroundColor: scheme.onPrimary,
        ),
        child: spinning
            ? SizedBox(
                height: 24,
                width: 24,
                child: CircularProgressIndicator(
                  strokeWidth: 2.5,
                  valueColor: AlwaysStoppedAnimation<Color>(scheme.onPrimary),
                ),
              )
            : Text(
                label,
                style: Theme.of(context).textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: scheme.onPrimary,
                    ),
              ),
      ),
    );
  }
}

/// Email, password, forgot password and Sign in.
class EmailSignInForm extends StatelessWidget {
  const EmailSignInForm({
    super.key,
    required this.strings,
    required this.email,
    required this.password,
    required this.busy,
    required this.spinning,
    required this.onSubmit,
    required this.onForgotPassword,
  });

  final SignInStrings strings;
  final TextEditingController email;
  final TextEditingController password;
  final bool busy;

  /// The Sign in button shows a spinner (an email action is running).
  final bool spinning;
  final VoidCallback onSubmit;
  final VoidCallback onForgotPassword;

  @override
  Widget build(BuildContext context) {
    return AutofillGroup(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _field(context,
              controller: email,
              label: strings.email,
              hint: strings.emailHint,
              icon: Icons.person_outline,
              keyboard: TextInputType.emailAddress,
              autofill: AutofillHints.email,
              next: true,
              busy: busy),
          const SizedBox(height: 10),
          _field(context,
              controller: password,
              label: strings.password,
              hint: strings.passwordHint,
              icon: Icons.lock_outline,
              password: true,
              autofill: AutofillHints.password,
              busy: busy,
              onSubmit: onSubmit),
          const SizedBox(height: 8),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(onPressed: busy ? null : onForgotPassword, child: Text(strings.forgotPassword)),
          ),
          const SizedBox(height: 14),
          PrimaryButton(label: strings.signIn, busy: busy, spinning: spinning, onPressed: onSubmit),
        ],
      ),
    );
  }
}

/// Username (when the app saves one), email, password and Create account.
class SignUpForm extends StatelessWidget {
  const SignUpForm({
    super.key,
    required this.strings,
    required this.showUsername,
    required this.email,
    required this.password,
    required this.username,
    required this.busy,
    required this.spinning,
    required this.onSubmit,
  });

  final SignInStrings strings;
  final bool showUsername;
  final TextEditingController email;
  final TextEditingController password;
  final TextEditingController username;
  final bool busy;
  final bool spinning;
  final VoidCallback onSubmit;

  @override
  Widget build(BuildContext context) {
    return AutofillGroup(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (showUsername) ...[
            _field(context,
                controller: username,
                label: strings.username,
                hint: strings.usernameHint,
                icon: Icons.person_outline,
                autofill: AutofillHints.newUsername,
                next: true,
                busy: busy),
            const SizedBox(height: 10),
          ],
          _field(context,
              controller: email,
              label: strings.email,
              hint: strings.newEmailHint,
              icon: Icons.email_outlined,
              keyboard: TextInputType.emailAddress,
              autofill: AutofillHints.email,
              next: true,
              busy: busy),
          const SizedBox(height: 10),
          _field(context,
              controller: password,
              label: strings.password,
              hint: strings.newPasswordHint,
              icon: Icons.lock_outline,
              password: true,
              autofill: AutofillHints.newPassword,
              busy: busy,
              onSubmit: onSubmit),
          const SizedBox(height: 14),
          PrimaryButton(label: strings.createAccount, busy: busy, spinning: spinning, onPressed: onSubmit),
        ],
      ),
    );
  }
}

/// A line, a muted text, a line.
class OrDivider extends StatelessWidget {
  const OrDivider({super.key, required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final line = Expanded(child: Divider(color: scheme.outline.withValues(alpha: 0.5)));
    return Row(
      children: [
        line,
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12),
          child: Text(
            text,
            style: Theme.of(context).textTheme.bodySmall?.copyWith(
                  color: scheme.onSurface.withValues(alpha: 0.6),
                ),
          ),
        ),
        Expanded(child: Divider(color: scheme.outline.withValues(alpha: 0.5))),
      ],
    );
  }
}

/// A small muted text button (switch tabs).
class MutedTextButton extends StatelessWidget {
  const MutedTextButton({super.key, required this.text, required this.onPressed});

  final String text;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    final color = Theme.of(context).colorScheme.onSurface.withValues(alpha: 0.6);
    return TextButton(
      onPressed: onPressed,
      style: TextButton.styleFrom(
        foregroundColor: color,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        minimumSize: Size.zero,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      child: Text(text, style: Theme.of(context).textTheme.bodySmall?.copyWith(color: color)),
    );
  }
}

/// Apple's own Sign in with Apple button (App Store review asks for it),
/// Google's under it, both full width. Null callbacks hide a button.
class SocialSignIn extends StatelessWidget {
  const SocialSignIn({
    super.key,
    required this.strings,
    required this.signUp,
    required this.busy,
    this.busyWith,
    this.onGoogle,
    this.onApple,
  });

  final SignInStrings strings;

  /// On the Sign up tab: "Sign up with Apple".
  final bool signUp;
  final bool busy;

  /// The method running, whose button shows a spinner.
  final SignInMethod? busyWith;
  final VoidCallback? onGoogle;
  final VoidCallback? onApple;

  bool get hasButtons => onGoogle != null || onApple != null;

  @override
  Widget build(BuildContext context) {
    final dark = Theme.of(context).brightness == Brightness.dark;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (onApple != null)
          Opacity(
            opacity: busy && busyWith != SignInMethod.apple ? 0.5 : 1,
            child: IgnorePointer(
              ignoring: busy,
              child: busyWith == SignInMethod.apple
                  ? _AppleSpinner(dark: dark)
                  : SignInWithAppleButton(
                      onPressed: onApple!,
                      text: signUp ? strings.signUpWithApple : strings.signInWithApple,
                      height: _buttonHeight,
                      style: dark ? SignInWithAppleButtonStyle.white : SignInWithAppleButtonStyle.black,
                      borderRadius: const BorderRadius.all(Radius.circular(8)),
                    ),
            ),
          ),
        if (onApple != null && onGoogle != null) const SizedBox(height: 10),
        if (onGoogle != null)
          _OutlinedLogoButton(
            label: strings.google,
            logo: const GoogleLogo(size: _logoSize),
            busy: busy,
            spinning: busyWith == SignInMethod.google,
            onPressed: onGoogle!,
          ),
      ],
    );
  }
}

const _buttonHeight = 44.0;

/// The Apple button's shape while its sheet is open.
class _AppleSpinner extends StatelessWidget {
  const _AppleSpinner({required this.dark});

  final bool dark;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: _buttonHeight,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        color: dark ? Colors.white : Colors.black,
        borderRadius: BorderRadius.circular(8),
      ),
      child: SizedBox.square(
        dimension: _logoSize,
        child: CircularProgressIndicator(strokeWidth: 2, color: dark ? Colors.black : Colors.white),
      ),
    );
  }
}

const _logoSize = 18.0;

class _OutlinedLogoButton extends StatelessWidget {
  const _OutlinedLogoButton({
    required this.label,
    required this.logo,
    required this.busy,
    required this.spinning,
    required this.onPressed,
  });

  final String label;
  final Widget logo;
  final bool busy;
  final bool spinning;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return SizedBox(
      height: _buttonHeight,
      child: OutlinedButton.icon(
        onPressed: busy ? null : onPressed,
        icon: spinning
            ? const SizedBox(
                width: _logoSize,
                height: _logoSize,
                child: CircularProgressIndicator(strokeWidth: 2),
              )
            : logo,
        label: Text(label),
        style: OutlinedButton.styleFrom(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          side: BorderSide(color: scheme.outline.withValues(alpha: 0.5)),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
          foregroundColor: scheme.onSurface,
          textStyle: Theme.of(context).textTheme.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
        ),
      ),
    );
  }
}

/// Google's four-colour "G", drawn (no network image, works offline).
class GoogleLogo extends StatelessWidget {
  const GoogleLogo({super.key, this.size = _logoSize});

  final double size;

  @override
  Widget build(BuildContext context) =>
      SizedBox.square(dimension: size, child: const CustomPaint(painter: _GooglePainter()));
}

class _GooglePainter extends CustomPainter {
  const _GooglePainter();

  static const _blue = Color(0xFF4285F4);
  static const _green = Color(0xFF34A853);
  static const _yellow = Color(0xFFFBBC05);
  static const _red = Color(0xFFEA4335);

  @override
  void paint(Canvas canvas, Size size) {
    final stroke = size.width * 0.2;
    final radius = (size.width - stroke) / 2;
    final center = size.center(Offset.zero);
    final rect = Rect.fromCircle(center: center, radius: radius);
    double rad(double degrees) => degrees * math.pi / 180;
    void arc(Color color, double from, double sweep) => canvas.drawArc(
          rect,
          rad(from),
          rad(sweep),
          false,
          Paint()
            ..color = color
            ..style = PaintingStyle.stroke
            ..strokeWidth = stroke,
        );
    arc(_blue, -15, 60);
    arc(_green, 45, 95);
    arc(_yellow, 140, 65);
    arc(_red, 205, 110);
    canvas.drawRect(
      Rect.fromLTRB(center.dx, center.dy - stroke / 2, center.dx + radius + stroke / 2, center.dy + stroke / 2),
      Paint()..color = _blue,
    );
  }

  @override
  bool shouldRepaint(_GooglePainter oldDelegate) => false;
}

/// Forgot password: the email to send the link to (prefilled).
class ResetPasswordDialog extends StatefulWidget {
  const ResetPasswordDialog({super.key, required this.strings, this.initialEmail = ''});

  final SignInStrings strings;
  final String initialEmail;

  @override
  State<ResetPasswordDialog> createState() => _ResetPasswordDialogState();
}

class _ResetPasswordDialogState extends State<ResetPasswordDialog> {
  late final _email = TextEditingController(text: widget.initialEmail);

  @override
  void dispose() {
    _email.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.strings;
    return AlertDialog(
      title: Text(s.resetTitle),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(s.resetMessage),
          const SizedBox(height: 16),
          TextField(
            controller: _email,
            keyboardType: TextInputType.emailAddress,
            autocorrect: false,
            decoration: InputDecoration(labelText: s.email, hintText: s.emailHint),
          ),
        ],
      ),
      actions: [
        TextButton(onPressed: () => Navigator.of(context).pop(), child: Text(s.cancel)),
        FilledButton(onPressed: () => Navigator.of(context).pop(_email.text), child: Text(s.sendResetLink)),
      ],
    );
  }
}
