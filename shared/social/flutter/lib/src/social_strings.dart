/// Texts of the friend actions. English defaults; apps pass translations.
/// `{name}` is the other user's name.
class SocialStrings {
  const SocialStrings({
    this.cancelRequestTitle = 'Cancel friend request?',
    this.cancelRequestBody = 'Cancel your friend request to {name}?',
    this.cancelRequestConfirm = 'Cancel request',
    this.removeFriendTitle = 'Remove friend?',
    this.removeFriendBody = 'Remove {name} from your friends?',
    this.removeFriendConfirm = 'Remove',
    this.unblockTitle = 'Unblock user?',
    this.unblockBody = 'Unblock {name}?',
    this.unblockConfirm = 'Unblock',
    this.keep = 'Keep',
    this.accept = 'Accept',
    this.decline = 'Decline',
    this.requestSent = 'Friend request sent',
    this.requestCancelled = 'Friend request cancelled',
    this.requestAccepted = 'Friend request accepted',
    this.requestDeclined = 'Friend request declined',
    this.friendRemoved = 'Friend removed',
    this.unblocked = 'User unblocked',
    this.failed = 'Something went wrong. Please try again.',
  });

  final String cancelRequestTitle;
  final String cancelRequestBody;
  final String cancelRequestConfirm;
  final String removeFriendTitle;
  final String removeFriendBody;
  final String removeFriendConfirm;
  final String unblockTitle;
  final String unblockBody;
  final String unblockConfirm;
  final String keep;
  final String accept;
  final String decline;
  final String requestSent;
  final String requestCancelled;
  final String requestAccepted;
  final String requestDeclined;
  final String friendRemoved;
  final String unblocked;
  final String failed;
}
