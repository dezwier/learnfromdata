/// The texts of [SignInView], English by default. An app with translations
/// passes its own.
class SignInStrings {
  const SignInStrings({
    this.signIn = 'Sign in',
    this.signUp = 'Sign up',
    this.welcomeBack = 'Welcome back',
    this.createAnAccount = 'Create an account',
    this.email = 'Email',
    this.emailHint = 'Enter your email',
    this.newEmailHint = 'Enter your email',
    this.password = 'Password',
    this.passwordHint = 'Enter your password',
    this.newPasswordHint = 'Create a password',
    this.username = 'Username',
    this.usernameHint = 'Choose a username',
    this.usernameMinLength = 3,
    this.usernameTooShort = 'Username must be at least {min} characters',
    this.forgotPassword = 'Forgot password?',
    this.createAccount = 'Create account',
    this.orContinueWith = 'Or continue with',
    this.noAccount = "Don't have an account? Sign up",
    this.haveAccount = 'Already have an account? Sign in',
    this.google = 'Google',
    this.apple = 'Apple',
    this.signInWithApple = 'Sign in with Apple',
    this.signUpWithApple = 'Sign up with Apple',
    this.fillAllFields = 'Please fill in all fields',
    this.enterEmailFirst = 'Enter your email first',
    this.resetTitle = 'Reset password',
    this.resetMessage = "Enter your email and we'll send you a link to reset your password.",
    this.sendResetLink = 'Send reset link',
    this.resetSent = 'If an account exists for that email, we sent a reset link.',
    this.cancel = 'Cancel',
    this.failed = 'Something went wrong. Try again.',
    this.offline = 'No connection. Try again.',
  });

  final String signIn;
  final String signUp;
  final String welcomeBack;
  final String createAnAccount;
  final String email;
  final String emailHint;

  /// The email hint on the Sign up tab.
  final String newEmailHint;
  final String password;
  final String passwordHint;

  /// The password hint on the Sign up tab.
  final String newPasswordHint;
  final String username;
  final String usernameHint;

  /// The shortest username the Sign up tab takes; [usernameTooShort] fills in `{min}`.
  final int usernameMinLength;
  final String usernameTooShort;
  final String forgotPassword;
  final String createAccount;
  final String orContinueWith;
  final String noAccount;
  final String haveAccount;

  /// The label of the Google button; [apple] names Apple in messages.
  final String google;
  final String apple;

  /// Apple's own button, on the Sign in and the Sign up tab (Apple's
  /// approved titles: keep "Sign in with Apple" or a translation of it).
  final String signInWithApple;
  final String signUpWithApple;
  final String fillAllFields;

  /// Forgot password with the dialog's email left empty.
  final String enterEmailFirst;

  /// The forgot-password dialog.
  final String resetTitle;
  final String resetMessage;
  final String sendResetLink;

  /// After a reset link was asked for; never says whether the email is known.
  final String resetSent;
  final String cancel;

  /// For an error that is not an `AccountException` or an `ApiException`.
  final String failed;
  final String offline;
}
