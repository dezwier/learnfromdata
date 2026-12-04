// Private apps (../private/<slug>/ in the repo): each runs as its own Railway service behind
// the /private/ login. The site page /private/<slug>/ shows it under the standard top bar,
// with the app itself in an iframe at /private/<slug>/app/ (nginx proxies that to the service).
// The homepage lists them among the web apps only when signed in (from /private/session).
export const privateApps = [{ slug: "accounting", title: "Accounting" }];
