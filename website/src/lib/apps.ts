import { BUILD } from "./artifacts";
import type { PromoBlock } from "./products";
import { mesozoicaPromo, talivoPromo } from "./products";
import {
  CYCLETRAVELS_APP_STORE_URL,
  CYCLETRAVELS_PLAY_STORE_URL,
  ENCYCLOPIA_APP_STORE_URL,
  ENCYCLOPIA_PLAY_STORE_URL,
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

/** Live once one store listing is public; until then [fallback]. */
const statusFor = (appStoreUrl: string, playStoreUrl: string, fallback: AppStatus): AppStatus =>
  appStoreUrl || playStoreUrl ? "live" : fallback;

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
  /** The detail page's text under the tagline. */
  intro?: string[];
  features?: PromoBlock[];
};

export const apps: App[] = [
  {
    slug: "talivo",
    name: "Talivo",
    href: "/talivo",
    logo: `/work/logos/talivo-mark.png?v=${BUILD}`,
    status: "live",
    platform: "iOS & Android",
    tagline: "Learn any language with cards from your own world: pronunciation, spaced repetition, 115+ languages.",
    tint: "#65826a",
    frame: "phone",
    shots: talivoShots,
    appStoreUrl: TALIVO_APP_STORE_URL,
    playStoreUrl: TALIVO_PLAY_STORE_URL,
    intro: [
      "Capture a moment, keep the pronunciation, and review with spaced repetition, in 115+ languages including Latin and Sanskrit, across 30 scripts.",
    ],
    features: talivoPromo,
  },
  {
    slug: "mesozoica",
    name: "Mesozoica",
    href: "/mesozoica",
    logo: `/work/logos/mesozoica-mark.png?v=${BUILD}`,
    status: statusFor(MESOZOICA_APP_STORE_URL, MESOZOICA_PLAY_STORE_URL, "soon"),
    platform: "iOS & Android",
    tagline: "Find fossils where you walk. A location-based paleontology game with museum-grade catalogs.",
    tint: "#846a49",
    frame: "phone",
    shots: mesozoicaShots,
    appStoreUrl: MESOZOICA_APP_STORE_URL,
    playStoreUrl: MESOZOICA_PLAY_STORE_URL,
    intro: [
      "Real and generated field sites, museum-grade dinosaur and fossil catalogs, tools, and a scientifically grounded collection.",
    ],
    features: mesozoicaPromo,
  },
  {
    slug: "cycletravels",
    name: "Cycle Travels",
    href: "/cycletravels",
    logo: `/work/logos/cycletravels-mark.png?v=${BUILD}`,
    status: statusFor(CYCLETRAVELS_APP_STORE_URL, CYCLETRAVELS_PLAY_STORE_URL, "dev"),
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
      "Cycle Travels is a home for travelling by bike. Your rides come in automatically and land on one map, so years of riding across Europe and beyond read as one story.",
      "Group rides into travels, like two weeks through Kyrgyzstan or a summer ride to the North Cape, and see each one summed up with its route, photos and the climbs that earned it.",
    ],
    appStoreUrl: CYCLETRAVELS_APP_STORE_URL,
    playStoreUrl: CYCLETRAVELS_PLAY_STORE_URL,
    features: [
      { kicker: "Map", title: "All your rides on one map", body: "Every ride you have logged, drawn on one map and coloured by trip, from your daily loop to the other side of the continent." },
      { kicker: "Rides", title: "Relive every ride", body: "Photos from the road, distance, climbing and moving time, with the full elevation profile of the day." },
      { kicker: "Travels", title: "Every trip, summed up", body: "Rides grouped into journeys: the route on the map, total kilometres, days, climbing and average speed at a glance." },
      { kicker: "Sync", title: "Synced and sorted", body: "Rides arrive from Strava on their own and are sorted by month, with distance, time and climbing per ride." },
    ],
  },
  {
    slug: "encyclopia",
    name: "Encyclopia",
    href: "/encyclopia",
    logo: `/work/logos/encyclopia-mark.png?v=${BUILD}`,
    status: statusFor(ENCYCLOPIA_APP_STORE_URL, ENCYCLOPIA_PLAY_STORE_URL, "dev"),
    platform: "iOS, Android & web",
    tagline: "Learn anything, one idea at a time, on a living map of every topic, from dinosaurs to diapers.",
    tint: "#86A9CB",
    frame: "phone",
    shots: [
      { src: "/work/encyclopia/04-explore.jpg", alt: "From dinosaurs to diapers: the map around Infant Care" },
      { src: "/work/encyclopia/05-learn.jpg", alt: "Lessons on what matters to you: social smile timing" },
      { src: "/work/encyclopia/06-feedback.jpg", alt: "Know right away why it's right: feedback on a check question" },
      { src: "/work/encyclopia/01-universe.jpg", alt: "Every topic on one living map: Tyrannosaurus and its neighbouring topics" },
      { src: "/work/encyclopia/02-lesson.jpg", alt: "Learn one idea at a time: a short lesson on Tyrannosaurus growth" },
      { src: "/work/encyclopia/03-check.jpg", alt: "Quick checks that make it stick: a multiple-choice question answered correctly" },
      { src: "/work/encyclopia/07-review.jpg", alt: "Remember it for good: the testing track with learning bins" },
      { src: "/work/encyclopia/08-profile.jpg", alt: "See what you are learning about: topics ranked on your profile" },
    ],
    intro: [
      "Encyclopia turns any subject into a living map. Open a topic and the tiles around it appear: what it builds on, what sits next to it, and where it leads, whether that is Tyrannosaurus or infant care.",
      "Tap a tile to learn one idea at a time: a picture, a short explanation and a quick check with instant feedback. What you get right comes back for review until you have it for good.",
    ],
    appStoreUrl: ENCYCLOPIA_APP_STORE_URL,
    playStoreUrl: ENCYCLOPIA_PLAY_STORE_URL,
    features: [
      { kicker: "Explore", title: "Every topic on one map", body: "Topics are hexagon tiles with their own images. Every search grows the same shared map, so it gets richer as people learn." },
      { kicker: "Learn", title: "One idea at a time", body: "Each lesson is one small, illustrated idea you can read in a minute, generated when you open the tile." },
      { kicker: "Check", title: "Instant feedback", body: "A quick multiple-choice, true or false or fill-in check after each idea, with the reason why the answer is right." },
      { kicker: "Remember", title: "Reviews that make it stick", body: "Answered ideas move through learning bins, from learning to mastered, and come back for review just before you forget." },
    ],
  },
];
