import 'dart:io' show Platform;

/// True when this isolate was launched by `flutter test`.
bool isFlutterTestProcess() => Platform.environment['FLUTTER_TEST'] == 'true';
