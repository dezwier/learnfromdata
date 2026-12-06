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

// ---- Admin: one private app with a switcher over the studio's apps, at PRIVATE_ORIGIN/admin/<slug>/,
// after an "All apps" overview at /admin/all/. Every app page has two views: its own Admin, and
// Usage (Railway CPU, memory, volumes, egress and cost, from private/platform at /admin/usage/app/).
// Each app's admin UI lives in that app's own repo, next to its API, and runs as its own Railway
// service; nginx shows it at /admin/<slug>/app/ and forwards its API calls (/admin/<slug>/api/...)
// to the app's API with a gateway key, after the same Google login as everything here. An app
// without an admin UI yet gets a placeholder page listing what is planned.
// To add one: build its admin with VITE_ADMIN_GATEWAY-style gateway mode (see talivo/admin-web,
// src/lib/gateway.ts), give its API an admin gateway key (talivo/api, app/core/security.py), add
// its locations to the private server in nginx.conf, then set `live: true` here.
export interface AdminApp {
  slug: string;
  name: string;
  logo: string;
  /** Its admin UI is deployed behind the gateway. */
  live: boolean;
  /** No admin of its own, only the usage view (learnfromdata.ai itself). */
  usageOnly?: boolean;
  /** One line on what the admin covers (or will). */
  summary: string;
  /** Placeholder only: what exists to build on, and what is planned. */
  exists?: string[];
  planned?: string[];
}

export const adminApps: AdminApp[] = [
  {
    slug: "learnfromdata",
    name: "learnfromdata.ai",
    logo: `/work/logos/lfd-mark.png?v=${BUILD}`,
    live: false,
    usageOnly: true,
    summary: "The website and the private apps.",
  },
  {
    slug: "talivo",
    name: "Talivo",
    logo: `/work/logos/talivo-mark.png?v=${BUILD}`,
    live: true,
    summary: "Cards, learning, guides, users, reports, config and ops.",
  },
  {
    slug: "mesozoica",
    name: "Mesozoica",
    logo: `/work/logos/mesozoica-mark.png?v=${BUILD}`,
    live: false,
    summary: "Game config, players and content.",
    exists: ["Admin API: game config documents with revisions (/admin/game-config), for is_admin users."],
    planned: ["Game config editor with revision history", "Player and usage overview", "Ops: jobs and workers"],
  },
  {
    slug: "encyclopia",
    name: "Encyclopia",
    logo: `/work/logos/encyclopia-mark.png?v=${BUILD}`,
    live: false,
    summary: "Topics, content quality and ranking.",
    exists: ["Admin API: delete content, ranking job settings and runs."],
    planned: ["Content browser with moderation", "Ranking runs and settings", "Learner usage overview"],
  },
  {
    slug: "cycletravels",
    name: "Cycle Travels",
    logo: `/work/logos/cycletravels-mark.png?v=${BUILD}`,
    live: false,
    summary: "Routes, forums and users.",
    exists: ["No admin API yet."],
    planned: ["Admin API with a gateway key", "Users and forum moderation", "Route and exploration stats"],
  },
];
