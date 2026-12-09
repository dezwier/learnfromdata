/// Shared sign-in, session and account code for the Learn from Data apps.
///
/// [AccountController] holds the Firebase logic; [AppSession], [SessionStore]
/// and [AccountApi] the app's own session and account calls (on lfd_api).
/// [SignInView] is the sign-in screen; [AccountSettingsSheet] the settings
/// sheet with [ProfileTab] and [AccountTab] (texts in [SignInStrings] and
/// [AccountStrings]). Behaviour is specified in ../SPEC.md.
library;

export 'src/account_backend.dart';
export 'src/avatar/avatars.dart';
export 'src/account_controller.dart';
export 'src/account_error_message.dart';
export 'src/account_exception.dart';
export 'src/provider_flows.dart' show FirebaseProviderFlows, ProviderFlows;
export 'src/session/account_api.dart';
export 'src/session/app_session.dart';
export 'src/session/session_store.dart';
export 'src/sign_in_method.dart';
export 'src/ui/account_settings_sheet.dart';
export 'src/ui/account_strings.dart';
export 'src/ui/account_tab.dart';
export 'src/ui/profile_tab.dart';
export 'src/ui/sign_in_strings.dart';
export 'src/ui/sign_in_view.dart';
