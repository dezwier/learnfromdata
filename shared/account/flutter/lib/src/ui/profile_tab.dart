import 'package:flutter/material.dart';
import 'package:lfd_settings/lfd_settings.dart';

import '../avatar/avatars.dart';
import 'account_strings.dart';

/// The Profile tab of an app's settings: the avatar (tap it to pick another),
/// username and full name, then the app's own fields. The app owns the
/// controllers and the one Save (see ../../SPEC.md).
class ProfileTab extends StatefulWidget {
  const ProfileTab({
    super.key,
    required this.avatar,
    required this.onAvatarChanged,
    this.avatarSeed = '',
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

  /// The chosen avatar id ([Avatars.ids]); null shows the one [avatarSeed] gets.
  final String? avatar;
  final ValueChanged<String> onAvatarChanged;

  /// The user's id, for the avatar of someone who never picked one.
  final Object avatarSeed;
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
  State<ProfileTab> createState() => _ProfileTabState();
}

class _ProfileTabState extends State<ProfileTab> {
  bool _picking = false;

  @override
  Widget build(BuildContext context) {
    final widget = this.widget;
    final strings = widget.strings;
    final extraFields = widget.extraFields;
    final scheme = Theme.of(context).colorScheme;
    return ListView(
      controller: widget.scrollController,
      padding: widget.padding,
      children: [
        Center(
          child: Semantics(
            button: true,
            label: strings.chooseAvatar,
            child: GestureDetector(
              key: const ValueKey('profile-avatar'),
              onTap: () => setState(() => _picking = !_picking),
              child: Stack(
                clipBehavior: Clip.none,
                children: [
                  LfdAvatar(id: widget.avatar, seed: widget.avatarSeed, size: 96),
                  Positioned(
                    right: -2,
                    bottom: -2,
                    child: Container(
                      padding: const EdgeInsets.all(6),
                      decoration: BoxDecoration(
                        color: scheme.primary,
                        shape: BoxShape.circle,
                        border: Border.all(color: scheme.surface, width: 2),
                      ),
                      child: Icon(_picking ? Icons.check : Icons.edit, size: 16, color: scheme.onPrimary),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        AnimatedSize(
          duration: const Duration(milliseconds: 200),
          alignment: Alignment.topCenter,
          child: _picking
              ? Padding(
                  padding: const EdgeInsets.only(top: 16),
                  child: AvatarPicker(
                    selected: Avatars.resolve(widget.avatar, seed: widget.avatarSeed),
                    onSelected: widget.onAvatarChanged,
                    size: 44,
                  ),
                )
              : const SizedBox(width: double.infinity),
        ),
        const SizedBox(height: 20),
        TextField(
          controller: widget.usernameController,
          textInputAction: TextInputAction.next,
          autocorrect: false,
          onChanged: widget.onUsernameChanged,
          decoration: SettingsFormStyles.fieldDecoration(
            context,
            labelText: strings.username,
            errorText: widget.usernameError,
            suffixIcon: widget.usernameSuffix,
          ),
        ),
        const SizedBox(height: 14),
        TextField(
          controller: widget.fullNameController,
          textCapitalization: TextCapitalization.words,
          maxLength: widget.fullNameMaxLength,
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
