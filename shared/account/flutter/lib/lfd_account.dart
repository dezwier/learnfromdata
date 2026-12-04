/// Shared sign-in and account logic for the Learn from Data apps.
///
/// Headless: each app keeps its own widgets and binds them to
/// [AccountController]. Behaviour is specified in ../SPEC.md.
library;

export 'src/account_backend.dart';
export 'src/account_controller.dart';
export 'src/account_exception.dart';
export 'src/provider_flows.dart' show FirebaseProviderFlows, ProviderFlows;
export 'src/sign_in_method.dart';
