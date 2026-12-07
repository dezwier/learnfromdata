/// The texts of [AccountTab] and [ProfileTab], English by default.
///
/// An app with translations passes its own: `{email}` and `{method}` are
/// replaced where a text names them.
class AccountStrings {
  const AccountStrings({
    this.email = 'Email',
    this.currentPassword = 'Current password',
    this.newPassword = 'New password',
    this.confirmPassword = 'Confirm new password',
    this.changeEmail = 'Change email',
    this.emailSent = 'We sent a confirmation link to {email}. Your email changes once you open it.',
    this.password = 'Password',
    this.addPasswordHint = 'Add a password to also sign in with your email.',
    this.changePassword = 'Change password',
    this.addPassword = 'Add password',
    this.passwordsDiffer = 'The new passwords do not match.',
    this.passwordAdded = 'Password added. You can now sign in with your email.',
    this.passwordChanged = 'Password changed.',
    this.signInMethods = 'Sign-in methods',
    this.linkedStatus = 'Linked',
    this.notLinkedStatus = 'Not linked',
    this.link = 'Link',
    this.add = 'Add',
    this.unlink = 'Unlink',
    this.onlyMethod = 'Only method',
    this.linkedNotice = '{method} linked.',
    this.unlinkedNotice = '{method} unlinked.',
    this.unlinkTitle = 'Unlink {method}?',
    this.unlinkBody = 'You will no longer be able to sign in with {method}.',
    this.dangerZone = 'Danger zone',
    this.deleteData = 'Delete data',
    this.deleteDataTitle = 'Delete your data?',
    this.dataDeleted = 'Your data was deleted.',
    this.deleteAccount = 'Delete account',
    this.deleteAccountTitle = 'Delete your account?',
    this.deleteAccountBody =
        'This permanently deletes your account, profile, photo and all your data. It cannot be undone.',
    this.typeToConfirm = 'Type {phrase} to confirm.',
    this.deleteDataPhrase = 'DELETE DATA',
    this.deleteAccountPhrase = 'DELETE',
    this.delete = 'Delete',
    this.cancel = 'Cancel',
    this.failed = 'Something went wrong. Try again.',
    this.username = 'Username',
    this.fullName = 'Full name',
  });

  final String email;
  final String currentPassword;
  final String newPassword;
  final String confirmPassword;
  final String changeEmail;
  final String emailSent;
  final String password;
  final String addPasswordHint;
  final String changePassword;
  final String addPassword;
  final String passwordsDiffer;
  final String passwordAdded;
  final String passwordChanged;
  final String signInMethods;
  final String linkedStatus;
  final String notLinkedStatus;
  final String link;

  /// The Password row's button when there is none yet: shows and focuses the
  /// password fields.
  final String add;
  final String unlink;
  final String onlyMethod;
  final String linkedNotice;
  final String unlinkedNotice;
  final String unlinkTitle;
  final String unlinkBody;
  final String dangerZone;
  final String deleteData;
  final String deleteDataTitle;
  final String dataDeleted;
  final String deleteAccount;
  final String deleteAccountTitle;
  final String deleteAccountBody;
  final String typeToConfirm;
  final String deleteDataPhrase;
  final String deleteAccountPhrase;
  final String delete;
  final String cancel;

  /// For an error that is not an [AccountException] (which has its message).
  final String failed;
  final String username;
  final String fullName;
}

/// [text] with each `{key}` replaced by its value.
String fillIn(String text, Map<String, String> values) {
  var out = text;
  values.forEach((key, value) => out = out.replaceAll('{$key}', value));
  return out;
}
