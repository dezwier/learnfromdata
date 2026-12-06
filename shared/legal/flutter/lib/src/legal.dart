import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';

/// The legal pages every app has on learnfromdata.ai (`/<app>/<slug>`).
enum LegalPage {
  privacy('privacy', 'Privacy Policy'),
  terms('terms', 'Terms and Conditions'),
  community('community', 'Community Guidelines'),
  deleteAccount('delete-account', 'Delete account'),
  deleteData('delete-data', 'Delete data');

  const LegalPage(this.slug, this.title);

  final String slug;

  /// English title; apps with translations pass their own to [LegalLinks].
  final String title;

  /// `https://learnfromdata.ai/<app>/<slug>`.
  Uri url(String app) => Uri.parse('https://learnfromdata.ai/$app/$slug');
}

/// The pages a store listing needs: privacy, terms and how to delete account and data.
const List<LegalPage> kStoreLegalPages = [
  LegalPage.privacy,
  LegalPage.terms,
  LegalPage.deleteAccount,
  LegalPage.deleteData,
];

/// Opens a legal page in the in-app browser (the system browser where there is none).
Future<bool> openLegalPage(String app, LegalPage page) async {
  final url = page.url(app);
  try {
    if (await launchUrl(url, mode: LaunchMode.inAppBrowserView)) return true;
  } catch (_) {
    // Fall through to the system browser.
  }
  return launchUrl(url, mode: LaunchMode.externalApplication);
}

/// "Legal" and one row per page, for the App tab. [app] is the site path: `talivo`,
/// `mesozoica`, `cycletravels`.
class LegalLinks extends StatelessWidget {
  const LegalLinks({
    super.key,
    required this.app,
    this.pages = kStoreLegalPages,
    this.title = 'Legal',
    this.titles = const {},
    this.open = openLegalPage,
  });

  final String app;
  final List<LegalPage> pages;
  final String title;

  /// Translated page titles; English [LegalPage.title] otherwise.
  final Map<LegalPage, String> titles;

  /// How a page opens (tests replace it).
  final Future<bool> Function(String app, LegalPage page) open;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(title, style: theme.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.bold)),
        const SizedBox(height: 4),
        for (final page in pages)
          ListTile(
            contentPadding: EdgeInsets.zero,
            dense: true,
            title: Text(titles[page] ?? page.title),
            trailing: const Icon(Icons.open_in_new, size: 18),
            onTap: () => open(app, page),
          ),
      ],
    );
  }
}
