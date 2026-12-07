import { BUILD } from "./artifacts";
// Private apps live on their own origin (see website/nginx.conf), behind Sign in with Google.
export const PRIVATE_ORIGIN = "https://private.learnfromdata.ai";

// Private apps (../private/<slug>/ in the repo): each runs as its own Railway service behind
// the login. The site page (built at /private/<slug>/, served at PRIVATE_ORIGIN/<slug>/) shows it
// under the standard top bar, with the app itself in an iframe at /<slug>/app/ (nginx proxies
// that to the service). The homepage lists them among the web apps only when signed in (from
// PRIVATE_ORIGIN/session).
export const privateApps = [
  { slug: "accounting", title: "Accounting" },
  { slug: "code", title: "Code Analysis" },
];

// ---- The studio's apps, for two separate apps that both switch between them:
// - App Monitoring (Hosting and AI Models, private/platform): public at learnfromdata.ai/usage/<slug>/
//   (and /usage/all/), the full view with Railway's bill at PRIVATE_ORIGIN/monitoring/<slug>/.
// - Admin (Users, Ops and the app's own pages, private/admin): only at PRIVATE_ORIGIN/admin/<slug>/,
//   for the apps with `admin`. nginx shows its UI at /admin/<slug>/app/ and forwards its API calls
//   (/admin/<slug>/api/...) to the app's API with a gateway key. To add an app: "Adding an app"
//   in shared/admin/SPEC.md, then give it `admin` here.
export interface StudioApp {
  slug: string;
  name: string;
  logo: string;
  /** Has an admin: one line on what it covers. */
  admin?: string;
}

export const studioApps: StudioApp[] = [
  { slug: "learnfromdata", name: "learnfromdata.ai", logo: `/work/logos/lfd-mark.png?v=${BUILD}` },
  {
    slug: "talivo",
    name: "Talivo",
    logo: `/work/logos/talivo-mark.png?v=${BUILD}`,
    admin: "Cards, learning, guides, users, reports, config and ops.",
  },
  {
    slug: "mesozoica",
    name: "Mesozoica",
    logo: `/work/logos/mesozoica-mark.png?v=${BUILD}`,
    admin: "Users and ops (job queue, scheduled jobs).",
  },
  {
    slug: "encyclopia",
    name: "Encyclopia",
    logo: `/work/logos/encyclopia-mark.png?v=${BUILD}`,
    admin: "Users and ops (job queue, scheduled jobs).",
  },
  {
    slug: "cycletravels",
    name: "Cycle Travels",
    logo: `/work/logos/cycletravels-mark.png?v=${BUILD}`,
    admin: "Users and ops (job queue).",
  },
];

export const adminApps = studioApps.filter((a) => a.admin);
