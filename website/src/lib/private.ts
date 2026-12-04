// Private apps live on their own origin (see website/nginx.conf), behind Sign in with Google.
export const PRIVATE_ORIGIN = "https://private.learnfromdata.ai";

// Private apps (../private/<slug>/ in the repo): each runs as its own Railway service behind
// the login. The site page (built at /private/<slug>/, served at PRIVATE_ORIGIN/<slug>/) shows it
// under the standard top bar, with the app itself in an iframe at /<slug>/app/ (nginx proxies
// that to the service). The homepage lists them among the web apps only when signed in (from
// PRIVATE_ORIGIN/session).
export const privateApps = [{ slug: "accounting", title: "Accounting" }];
