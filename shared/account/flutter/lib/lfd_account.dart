/// Shared sign-in and account logic for the Learn from Data apps.
///
/// [AccountController] holds the logic; [AccountTab] and [ProfileTab] are the
/// settings tabs every app shows (texts in [AccountStrings]). The sign-in
/// screen stays each app's own. Behaviour is specified in ../SPEC.md.
library;

export 'src/account_backend.dart';
export 'src/account_controller.dart';
export 'src/account_exception.dart';
export 'src/provider_flows.dart' show FirebaseProviderFlows, ProviderFlows;
export 'src/sign_in_method.dart';
export 'src/ui/account_strings.dart';
export 'src/ui/account_tab.dart';
export 'src/ui/profile_tab.dart';
