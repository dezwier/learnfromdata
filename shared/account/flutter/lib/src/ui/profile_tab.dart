import 'package:flutter/material.dart';
import 'package:lfd_settings/lfd_settings.dart';

import 'account_strings.dart';

/// The Profile tab of an app's settings: the app's avatar, username and full
/// name, then the app's own fields. The app owns the controllers and the one
/// Save (see ../../SPEC.md).
class ProfileTab extends StatelessWidget {
  const ProfileTab({
    super.key,
    required this.avatar,
    required this.usernameController,
    required this.fullNameController,
    this.usernameError,
    this.usernameSuffix,
    this.onUsernameChanged,
    this.extraFields = const [],
    this.fullNameMaxLength = 100,
    this.strings = const AccountStrings(),
    this.scrollController,
    this.padding = const EdgeInsets.fromLTRB(16, 20, 16, 24),
  });

  /// The photo and its buttons, centred at the top.
  final Widget avatar;
  final TextEditingController usernameController;
  final TextEditingController fullNameController;

  /// E.g. "Already taken", from the app's availability check.
  final String? usernameError;

  /// E.g. a spinner or a tick while that check runs.
  final Widget? usernameSuffix;
  final ValueChanged<String>? onUsernameChanged;

  /// Under the name (e.g. location, bio).
  final List<Widget> extraFields;

  /// The API's limit on the full name.
  final int fullNameMaxLength;
  final AccountStrings strings;
  final ScrollController? scrollController;
  final EdgeInsets padding;

  @override
  Widget build(BuildContext context) {
    return ListView(
      controller: scrollController,
      padding: padding,
      children: [
        Center(child: avatar),
        const SizedBox(height: 20),
        TextField(
          controller: usernameController,
          textInputAction: TextInputAction.next,
          autocorrect: false,
          onChanged: onUsernameChanged,
          decoration: SettingsFormStyles.fieldDecoration(
            context,
            labelText: strings.username,
            errorText: usernameError,
            suffixIcon: usernameSuffix,
          ),
        ),
        const SizedBox(height: 14),
        TextField(
          controller: fullNameController,
          textCapitalization: TextCapitalization.words,
          maxLength: fullNameMaxLength,
          textInputAction: extraFields.isEmpty ? TextInputAction.done : TextInputAction.next,
          decoration: SettingsFormStyles.fieldDecoration(
            context,
            labelText: strings.fullName,
            counterText: '',
          ),
        ),
        for (final field in extraFields) ...[const SizedBox(height: 14), field],
      ],
    );
  }
}
