import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_app_check/lfd_app_check.dart';

void main() {
  test('no header before there is a token', () {
    LfdAppCheck.token = null;
    expect(appCheckHeaders(), isEmpty);
    LfdAppCheck.token = '';
    expect(appCheckHeaders(), isEmpty);
  });

  test('the token goes in X-Firebase-AppCheck', () {
    LfdAppCheck.token = 'abc';
    expect(appCheckHeaders(), {'X-Firebase-AppCheck': 'abc'});
  });
}
