import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_legal/lfd_legal.dart';

void main() {
  test('pages live under the app on learnfromdata.ai', () {
    expect(LegalPage.deleteData.url('mesozoica').toString(), 'https://learnfromdata.ai/mesozoica/delete-data');
  });

  testWidgets('a row opens its page', (tester) async {
    final opened = <String>[];
    await tester.pumpWidget(MaterialApp(
      home: Scaffold(
        body: LegalLinks(
          app: 'talivo',
          pages: const [...kStoreLegalPages, LegalPage.community],
          titles: const {LegalPage.privacy: 'Privacybeleid'},
          open: (app, page) async {
            opened.add(page.url(app).path);
            return true;
          },
        ),
      ),
    ));
    expect(find.byType(ListTile), findsNWidgets(5));
    await tester.tap(find.text('Privacybeleid'));
    await tester.tap(find.text('Community Guidelines'));
    expect(opened, ['/talivo/privacy', '/talivo/community']);
  });
}
