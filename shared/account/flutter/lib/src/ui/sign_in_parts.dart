import 'package:flutter/material.dart';
import 'package:sign_in_with_apple/sign_in_with_apple.dart';

import 'sign_in_strings.dart';
import 'sign_in_view.dart' show SignUpField, SocialButtons;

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
  TextInputType? keyboard,
  VoidCallback? onSubmit,
}) {
  return TextField(
    controller: controller,
    decoration: _decoration(context, label, hint, icon),
    keyboardType: keyboard,
    obscureText: password,
    enabled: !busy,
    style: Theme.of(context).textTheme.bodyLarge,
    onSubmitted: onSubmit == null ? null : (_) => onSubmit(),
  );
}

/// The filled button of a form, with a spinner while [busy].
class PrimaryButton extends StatelessWidget {
  const PrimaryButton({super.key, required this.label, required this.busy, required this.onPressed});

  final String label;
  final bool busy;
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
        child: busy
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
    required this.onSubmit,
    required this.onForgotPassword,
  });

  final SignInStrings strings;
  final TextEditingController email;
  final TextEditingController password;
  final bool busy;
  final VoidCallback onSubmit;
  final VoidCallback onForgotPassword;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _field(context,
            controller: email,
            label: strings.email,
            hint: strings.emailHint,
            icon: Icons.person_outline,
            keyboard: TextInputType.emailAddress,
            busy: busy),
        const SizedBox(height: 10),
        _field(context,
            controller: password,
            label: strings.password,
            hint: strings.passwordHint,
            icon: Icons.lock_outline,
            password: true,
            busy: busy,
            onSubmit: onSubmit),
        const SizedBox(height: 8),
        Align(
          alignment: Alignment.centerRight,
          child: TextButton(onPressed: busy ? null : onForgotPassword, child: Text(strings.forgotPassword)),
        ),
        const SizedBox(height: 14),
        PrimaryButton(label: strings.signIn, busy: busy, onPressed: onSubmit),
      ],
    );
  }
}

/// The app's [fields], email, password and Create account.
class SignUpForm extends StatelessWidget {
  const SignUpForm({
    super.key,
    required this.strings,
    required this.fields,
    required this.email,
    required this.password,
    required this.username,
    required this.fullName,
    required this.busy,
    required this.onSubmit,
  });

  final SignInStrings strings;
  final Set<SignUpField> fields;
  final TextEditingController email;
  final TextEditingController password;
  final TextEditingController username;
  final TextEditingController fullName;
  final bool busy;
  final VoidCallback onSubmit;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (fields.contains(SignUpField.fullName)) ...[
          _field(context,
              controller: fullName,
              label: strings.fullName,
              hint: strings.fullNameHint,
              icon: Icons.badge_outlined,
              busy: busy),
          const SizedBox(height: 10),
        ],
        if (fields.contains(SignUpField.username)) ...[
          _field(context,
              controller: username,
              label: strings.username,
              hint: strings.usernameHint,
              icon: Icons.person_outline,
              busy: busy),
          const SizedBox(height: 10),
        ],
        _field(context,
            controller: email,
            label: strings.email,
            hint: strings.newEmailHint,
            icon: Icons.email_outlined,
            keyboard: TextInputType.emailAddress,
            busy: busy),
        const SizedBox(height: 10),
        _field(context,
            controller: password,
            label: strings.password,
            hint: strings.newPasswordHint,
            icon: Icons.lock_outline,
            password: true,
            busy: busy,
            onSubmit: onSubmit),
        const SizedBox(height: 14),
        PrimaryButton(label: strings.createAccount, busy: busy, onPressed: onSubmit),
      ],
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

/// Google and Apple, in the app's [style]. Null callbacks hide a button.
class SocialSignIn extends StatelessWidget {
  const SocialSignIn({
    super.key,
    required this.style,
    required this.strings,
    required this.signUp,
    required this.busy,
    this.onGoogle,
    this.onApple,
  });

  final SocialButtons style;
  final SignInStrings strings;
  final bool signUp;
  final bool busy;
  final VoidCallback? onGoogle;
  final VoidCallback? onApple;

  bool get hasButtons => onGoogle != null || onApple != null;

  static const _googleLogo = 'https://img.icons8.com/color/96/google-logo.png';
  static const _appleLogo = 'https://img.icons8.com/fluency/96/mac-os.png';

  @override
  Widget build(BuildContext context) {
    final google = onGoogle == null
        ? null
        : _OutlinedLogoButton(
            label: strings.google,
            logoUrl: _googleLogo,
            fallbackIcon: Icons.g_mobiledata,
            fallbackColor: const Color(0xFF4285F4),
            busy: busy,
            onPressed: onGoogle!,
          );
    if (style == SocialButtons.row) {
      final buttons = [
        if (google != null) google,
        if (onApple != null)
          _OutlinedLogoButton(
            label: strings.apple,
            logoUrl: _appleLogo,
            fallbackIcon: Icons.apple,
            fallbackColor: const Color(0xFF8E8E93),
            busy: busy,
            onPressed: onApple!,
          ),
      ];
      return Row(
        children: [
          for (var i = 0; i < buttons.length; i++) ...[
            Expanded(child: buttons[i]),
            if (i != buttons.length - 1) const SizedBox(width: 10),
          ],
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (onApple != null)
          IgnorePointer(
            ignoring: busy,
            child: SignInWithAppleButton(
              onPressed: onApple!,
              text: signUp ? strings.signUpWithApple : strings.signInWithApple,
              height: 44,
              style: Theme.of(context).brightness == Brightness.dark
                  ? SignInWithAppleButtonStyle.white
                  : SignInWithAppleButtonStyle.black,
              borderRadius: const BorderRadius.all(Radius.circular(8)),
            ),
          ),
        if (onApple != null && google != null) const SizedBox(height: 10),
        if (google != null) google,
      ],
    );
  }
}

class _OutlinedLogoButton extends StatelessWidget {
  const _OutlinedLogoButton({
    required this.label,
    required this.logoUrl,
    required this.fallbackIcon,
    required this.fallbackColor,
    required this.busy,
    required this.onPressed,
  });

  final String label;
  final String logoUrl;
  final IconData fallbackIcon;
  final Color fallbackColor;
  final bool busy;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return SizedBox(
      height: 44,
      child: OutlinedButton.icon(
        onPressed: busy ? null : onPressed,
        icon: _NetworkLogo(url: logoUrl, fallbackIcon: fallbackIcon, fallbackColor: fallbackColor),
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

class _NetworkLogo extends StatelessWidget {
  const _NetworkLogo({required this.url, required this.fallbackIcon, required this.fallbackColor});

  final String url;
  final IconData fallbackIcon;
  final Color fallbackColor;
  static const _size = 18.0;

  @override
  Widget build(BuildContext context) {
    final fallback = Icon(fallbackIcon, size: _size, color: fallbackColor);
    return Image.network(
      url,
      width: _size,
      height: _size,
      fit: BoxFit.contain,
      errorBuilder: (_, __, ___) => fallback,
      loadingBuilder: (context, child, progress) {
        if (progress == null) return child;
        return const SizedBox(
          width: _size,
          height: _size,
          child: Center(
            child: SizedBox(
              width: _size * 0.7,
              height: _size * 0.7,
              child: CircularProgressIndicator(strokeWidth: 1.8),
            ),
          ),
        );
      },
    );
  }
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
