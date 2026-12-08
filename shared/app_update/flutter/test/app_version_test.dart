import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_app_update/lfd_app_update.dart';

void main() {
  test('label has the build number when there is one', () {
    AppVersion.set('1.4.6', '50');
    expect(AppVersion.label, '1.4.6 (50)');
    AppVersion.set('1.4.6');
    expect(AppVersion.label, '1.4.6');
  });
}
