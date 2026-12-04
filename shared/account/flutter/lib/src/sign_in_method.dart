/// A way to sign in. Firebase holds every one of them (see SPEC.md).
enum SignInMethod {
  password('password', 'Password'),
  google('google.com', 'Google'),
  apple('apple.com', 'Apple');

  const SignInMethod(this.providerId, this.label);

  /// The Firebase provider id, as found in `User.providerData`.
  final String providerId;

  /// English name for messages; apps may localize their own.
  final String label;

  static SignInMethod? fromProviderId(String providerId) {
    for (final method in values) {
      if (method.providerId == providerId) return method;
    }
    return null;
  }
}
