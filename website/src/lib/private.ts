import { BUILD } from "./artifacts";
import studio from "./studio-apps.json";
// Private apps live on their own origin (see website/nginx.conf), behind Sign in with Google.
export const PRIVATE_ORIGIN = "https://private.learnfromdata.ai";

// Private apps (../private/<slug>/ in the repo): each runs as its own Railway service behind
// the login. The site page (built at /private/<slug>/, served at PRIVATE_ORIGIN/<slug>/) shows it
// under the standard top bar, with the app itself in an iframe at /<slug>/app/ (nginx proxies
// that to the service). The homepage lists them among the web apps only when signed in (from
// PRIVATE_ORIGIN/session). `wide`: the top bar spans the whole width, lined up with the app.
export const privateApps: { slug: string; title: string; wide?: boolean }[] = [
  { slug: "accounting", title: "Accounting" },
  { slug: "code", title: "Code Analysis" },
  { slug: "rides", title: "Cycle Travels", wide: true },
  { slug: "bank", title: "Bank" },
  { slug: "baby", title: "Baby" },
];

// ---- The studio's apps, for two separate apps that both switch between them:
// - App Monitoring (Hosting and AI Models, private/platform): at PRIVATE_ORIGIN/monitoring/<slug>/
//   (and /monitoring/all/), Railway's bill included; admins only (hidden from the public for now).
// - Admin (Users, Ops and the app's own pages, private/admin): only at PRIVATE_ORIGIN/admin/<slug>/,
//   for the apps with `admin`. nginx shows its UI at /admin/<slug>/app/ and forwards its API calls
//   (/admin/<slug>/api/...) to the app's API with a gateway key. To add an app: "Adding an app"
//   in shared/admin/SPEC.md, then give it `admin` in the repo's apps.json.
export interface StudioApp {
  slug: string;
  name: string;
  logo: string;
  /** Has an admin: one line on what it covers. */
  admin?: string;
}

// From the repo's apps.json (copied here as studio-apps.json by scripts/sync_apps.py).
export const studioApps: StudioApp[] = studio.apps.map((a) => ({
  slug: a.slug,
  name: a.name,
  logo: `/work/logos/${a.slug === "learnfromdata" ? "lfd" : a.slug}-mark.png?v=${BUILD}`,
  ...(a.admin ? { admin: a.admin } : {}),
}));

export const adminApps = studioApps.filter((a) => a.admin);
