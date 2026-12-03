import type { PromoBlock } from "./products";
import { mesozoicaPromo, talivoPromo } from "./products";
import {
  MESOZOICA_APP_STORE_URL,
  MESOZOICA_PLAY_STORE_URL,
  TALIVO_APP_STORE_URL,
  TALIVO_PLAY_STORE_URL,
} from "./stores";
import { mesozoicaShots, talivoShots, type Shot } from "./work";

export type AppStatus = "live" | "soon" | "dev";

export const STATUS_LABEL: Record<AppStatus, string> = {
  live: "Live",
  soon: "Launching soon",
  dev: "In development",
};

export type App = {
  slug: string;
  name: string;
  /** Detail page. Talivo and Mesozoica have their own pages; the rest use pages/[app].astro. */
  href: string;
  logo: string;
  status: AppStatus;
  platform: string;
  tagline: string;
  /** Brand colour, used to tint the card's screenshot stage. */
  tint: string;
  /** "phone" shows two overlapping phones; "browser" shows one browser window. */
  frame: "phone" | "browser";
  /** First two are shown on the homepage card; all are shown on the detail page. */
  shots: Shot[];
  /** True while shots are drawn placeholders, not real screenshots. */
  placeholderShots?: boolean;
  appStoreUrl?: string;
  playStoreUrl?: string;
  /** For apps without their own page: the detail page content. */
  intro?: string[];
  features?: PromoBlock[];
};

export const apps: App[] = [
  {
    slug: "talivo",
    name: "Talivo",
    href: "/talivo",
    logo: "/work/logos/talivo-mark.png",
    status: "live",
    platform: "iOS & Android",
    tagline: "Learn any language with cards from your own world: pronunciation, spaced repetition, 115+ languages.",
    tint: "#65826a",
    frame: "phone",
    shots: talivoShots,
    appStoreUrl: TALIVO_APP_STORE_URL,
    playStoreUrl: TALIVO_PLAY_STORE_URL,
    features: talivoPromo,
  },
  {
    slug: "mesozoica",
    name: "Mesozoica",
    href: "/mesozoica",
    logo: "/work/logos/mesozoica-mark.png",
    status: MESOZOICA_APP_STORE_URL || MESOZOICA_PLAY_STORE_URL ? "live" : "soon",
    platform: "iOS & Android",
    tagline: "Find fossils where you walk. A location-based paleontology game with museum-grade catalogs.",
    tint: "#846a49",
    frame: "phone",
    shots: mesozoicaShots,
    appStoreUrl: MESOZOICA_APP_STORE_URL,
    playStoreUrl: MESOZOICA_PLAY_STORE_URL,
    features: mesozoicaPromo,
  },
  {
    slug: "cycletravels",
    name: "CycleTravels",
    href: "/cycletravels",
    logo: "/work/logos/cycletravels-mark.png",
    status: "dev",
    platform: "iOS & Android",
    tagline: "Travel by bike. Every ride on one map, every trip summed up, with the photos and climbs to remember it by.",
    tint: "#5E8B73",
    frame: "phone",
    shots: [
      { src: "/work/cycletravels/01-map.jpg", alt: "All your rides on one map" },
      { src: "/work/cycletravels/02-ride.jpg", alt: "Relive every ride: photos, distance, climbing and elevation profile" },
      { src: "/work/cycletravels/03-trip.jpg", alt: "Every trip, summed up: route, distance, days and climbing" },
      { src: "/work/cycletravels/04-travels.jpg", alt: "Journeys worth remembering: travels with photos and route maps" },
      { src: "/work/cycletravels/05-rides.jpg", alt: "Every ride, synced and sorted by month" },
    ],
    intro: [
      "CycleTravels is a home for travelling by bike. Your rides come in automatically and land on one map, so years of riding across Europe and beyond read as one story.",
      "Group rides into travels, like two weeks through Kyrgyzstan or a summer ride to the North Cape, and see each one summed up with its route, photos and the climbs that earned it.",
    ],
    features: [
      { kicker: "Map", title: "All your rides on one map", body: "Every ride you have logged, drawn on one map and coloured by trip, from your daily loop to the other side of the continent." },
      { kicker: "Rides", title: "Relive every ride", body: "Photos from the road, distance, climbing and moving time, with the full elevation profile of the day." },
      { kicker: "Travels", title: "Every trip, summed up", body: "Rides grouped into journeys: the route on the map, total kilometres, days, climbing and average speed at a glance." },
      { kicker: "Sync", title: "Synced and sorted", body: "Rides arrive from Strava on their own and are sorted by month, with distance, time and climbing per ride." },
    ],
  },
  {
    slug: "learnfromai",
    name: "Learn from AI",
    href: "/learnfromai",
    logo: "/work/logos/learnfromai-mark.png",
    status: "dev",
    platform: "iOS, Android & web",
    tagline: "Learn anything, one idea at a time, on a living map of every topic, from dinosaurs to diapers.",
    tint: "#86A9CB",
    frame: "phone",
    shots: [
      { src: "/work/learnfromai/01-universe.jpg", alt: "Every topic on one living map: Tyrannosaurus and its neighbouring topics" },
      { src: "/work/learnfromai/02-lesson.jpg", alt: "Learn one idea at a time: a short lesson on Tyrannosaurus growth" },
      { src: "/work/learnfromai/03-check.jpg", alt: "Quick checks that make it stick: a multiple-choice question answered correctly" },
      { src: "/work/learnfromai/04-explore.jpg", alt: "From dinosaurs to diapers: the map around Infant Care" },
      { src: "/work/learnfromai/05-learn.jpg", alt: "Lessons on what matters to you: social smile timing" },
      { src: "/work/learnfromai/06-feedback.jpg", alt: "Know right away why it's right: feedback on a check question" },
      { src: "/work/learnfromai/07-review.jpg", alt: "Remember it for good: the testing track with learning bins" },
      { src: "/work/learnfromai/08-profile.jpg", alt: "See what you are learning about: topics ranked on your profile" },
    ],
    intro: [
      "Learn from AI turns any subject into a living map. Open a topic and the tiles around it appear: what it builds on, what sits next to it, and where it leads, whether that is Tyrannosaurus or infant care.",
      "Tap a tile to learn one idea at a time: a picture, a short explanation and a quick check with instant feedback. What you get right comes back for review until you have it for good.",
    ],
    features: [
      { kicker: "Explore", title: "Every topic on one map", body: "Topics are hexagon tiles with their own images. Every search grows the same shared map, so it gets richer as people learn." },
      { kicker: "Learn", title: "One idea at a time", body: "Each lesson is one small, illustrated idea you can read in a minute, generated when you open the tile." },
      { kicker: "Check", title: "Instant feedback", body: "A quick multiple-choice, true or false or fill-in check after each idea, with the reason why the answer is right." },
      { kicker: "Remember", title: "Reviews that make it stick", body: "Answered ideas move through learning bins, from learning to mastered, and come back for review just before you forget." },
    ],
  },
  {
    slug: "accounting",
    name: "Accounting",
    href: "/accounting",
    logo: "/work/logos/accounting-mark.svg",
    status: "dev",
    platform: "Web app",
    tagline: "A bookkeeping cockpit for a small company: results, bank, invoices and the checks that need action.",
    tint: "#2f6f5e",
    frame: "browser",
    placeholderShots: true,
    shots: [
      { src: "/work/accounting/01-overview.svg", alt: "Accounting income and expenses overview (preview)" },
      { src: "/work/accounting/02-checks.svg", alt: "Accounting checks that need action (preview)" },
    ],
    intro: [
      "A small web app on top of the company's bookkeeping software. It reads the books and shows them the way a director wants to see them: per year, per category, and with everything that looks wrong flagged.",
    ],
    features: [
      { kicker: "Result", title: "Income and expenses", body: "Income, expenses and result per year, with expenses grouped into categories that expand into their accounts." },
      { kicker: "Bank", title: "Every bank line explained", body: "Each line is matched to an invoice, booked directly, or flagged as unmatched." },
      { kicker: "Invoices", title: "What is paid and what is not", body: "Sales and purchase invoices with their status: paid, unpaid, partly paid, overdue or not booked yet." },
      { kicker: "Checks", title: "What needs action", body: "Missing standing orders, duplicate invoices, suppliers open too long and unusual balances, all in one list." },
    ],
  },
];
