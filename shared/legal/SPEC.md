# Legal spec

Where each app's privacy policy, terms and deletion pages live, and how the app shows them. The shared code is [`lfd_legal`](flutter/) for Flutter.

## One source: the website

The texts are markdown in this repo, `website/src/legal/<app>/`, served at `https://learnfromdata.ai/<app>/<slug>`:

| Page | Slug | File | Needed for |
| --- | --- | --- | --- |
| Privacy Policy | `privacy` | `privacy-policy.md` | App Store and Play listings |
| Terms and Conditions | `terms` | `terms-and-conditions.md` | Subscriptions (Apple asks for the terms link) |
| Community Guidelines | `community` | `community-guidelines.md` | Apps where users share content (Talivo) |
| Delete account | `delete-account` | `delete-account.md` | Play's account deletion URL |
| Delete data | `delete-data` | `delete-data.md` | Play's data deletion URL |

The page list per app is `website/src/lib/products.ts` (`*_LEGAL_PAGES`). Apps bundle no copies: one change on the site reaches every app at once, and the store listings link the same pages.

## App

The App tab ends with the Legal rows; each opens the page in the in-app browser:

```dart
const LegalLinks(app: 'mesozoica')                                   // privacy, terms, delete account, delete data
LegalLinks(app: 'talivo', pages: [...kStoreLegalPages, LegalPage.community])
openLegalPage('talivo', LegalPage.terms)                              // e.g. from a paywall
```

Titles are English by default; a translated app passes `titles`.

## Status

| App | Pages on the site | App |
| --- | --- | --- |
| Talivo | privacy, terms, community, delete account, delete data | `LegalLinks` |
| Mesozoica | privacy, terms, delete account, delete data | `LegalLinks` |
| Cycle Travels | privacy, terms, delete account, delete data | `LegalLinks` |
| Encyclopia | privacy, terms, delete account, delete data | `LegalLinks` |
