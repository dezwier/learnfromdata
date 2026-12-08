import 'package:lfd_api/lfd_api.dart';

import 'account_exception.dart';

/// One readable line for a failure from sign-in, the session or the settings
/// sheet: an [AccountException]'s message, an [ApiException]'s (the API's
/// `detail`; [offline] when there was no answer), else [failed].
String accountErrorMessage(
  Object error, {
  String failed = 'Something went wrong. Try again.',
  String offline = 'No connection. Try again.',
}) {
  if (error is AccountException) return error.message;
  if (error is ApiException) return error.isNetwork ? offline : error.message;
  return failed;
}
