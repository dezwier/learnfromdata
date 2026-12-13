// Standalone data pages from ../artifacts/<slug>/, copied into public/artifacts/ at build
// time by scripts/sync-artifacts.mjs and served full screen at /artifacts/<slug>/.
// Card pictures: public/work/web-apps/<slug>.jpg (dark, for both themes), made from the apps' own visuals by
// python3 scripts/make-webapp-thumbs.py (needs the dev server).
// Changes on every build: appended to artifact URLs so a deploy is never hidden by a cached copy.
export const BUILD = Date.now().toString(36);

export type Artifact = {
  slug: string;
  topic: string;
  title: string;
  blurb: string;
  /** A page of the site itself rather than an artifact (no /artifacts/<slug>/ page). */
  href?: string;
  /** Uses the whole screen width: the site's top bar spans it too (BaseLayout wide). */
  wide?: boolean;
};

export const artifacts: Artifact[] = [
  {
    slug: "budget",
    topic: "Public finance",
    title: "Government Budgets",
    blurb:
      "Where the money comes from and where it goes, for 31 European countries. Compare a category with the neighbours over thirty years, and across the map.",
  },
  {
    slug: "neural-net",
    topic: "Machine learning",
    title: "Neural Networks",
    blurb:
      "A small network learning live in your browser. Open it up layer by layer: one neuron, one matrix multiplication, and backpropagation stepping every weight downhill.",
  },
  {
    slug: "dog-breeds",
    topic: "Machine learning",
    title: "Dog Breeds",
    blurb:
      "Show it a dog and a conv net names the breed, then shows you what gave it away. See how two networks were trained on 20,000 photos, one from scratch and one standing on ImageNet's shoulders, and get the code to train your own.",
  },
  {
    slug: "llm",
    topic: "Machine learning",
    title: "Large Language Models",
    blurb:
      "A tiny language model learning in your browser. Build up from there: tokens, embeddings, attention, the transformer block, temperature, and how a text predictor becomes an assistant.",
  },
  {
    slug: "israel-palestine",
    topic: "History",
    title: "Palestine and Israel",
    blurb:
      "A timeline of the major events since 1917, how the land has been divided from the 1947 UN plan to today, and the toll of every war on both sides.",
  },
  {
    slug: "dino-tree",
    topic: "Natural history",
    title: "Tree of Dinosaurs",
    blurb:
      "Every dinosaur genus in Mesozoica's catalogue on one family tree, set against 170 million years. Open a family, meet who lived side by side, and watch them rise and fall.",
  },
  {
    slug: "brain",
    topic: "Neuroscience",
    title: "The Brain",
    wide: true,
    blurb:
      "A real human brain to turn around and open up. Click any of 46 parts to see what it does, follow a signal from the eye to the hand, watch the body clock reset itself, and zoom in to the single neuron.",
  },
  {
    slug: "pregnancy",
    topic: "Health",
    title: "From Conception to Birth",
    blurb:
      "Forty weeks on one scroll: watch the baby grow from a single cell to a newborn, with what changes in your body, the scans and tests, what to eat and avoid, and when to call.",
  },
  {
    slug: "architecture",
    topic: "Software",
    title: "Anatomy of an App",
    blurb:
      "The nine questions every app answers, on one diagram: what each building block does, what passes between them, and how a single tap travels through the whole system.",
  },
  {
    slug: "health",
    topic: "Health",
    title: "Health Viewer",
    blurb:
      "Open your Apple Health export and see it as charts: heart rate, HRV, breathing, temperature and oxygen; steps, calories and workouts; and how long and how well you sleep. Try it on the maker's own data, or log in and open your own: it never leaves the browser.",
  },
];

// Pages of the site shown among the web apps, after the artifacts.
export const sitePages: Artifact[] = [
  {
    slug: "accounting",
    topic: "Finance",
    title: "Accounting",
    blurb:
      "Results, bank, invoices and automatic checks on your Yuki books. Try it on a demo company, or log in and connect your own Yuki.",
    href: "https://private.learnfromdata.ai/accounting/",
  },
  {
    slug: "usage",
    topic: "Studio",
    title: "App Monitoring",
    blurb:
      "Keep an eye on every app in the studio: live CPU, memory, storage and traffic on its hosting, the AI models it calls, and what each one costs this month.",
    href: "/monitoring/all/",
  },
  {
    slug: "code",
    topic: "Studio",
    title: "Code Analysis",
    blurb:
      "Keep vibe-coded codebases in shape: lines of code over time, dead code, duplication and the longest files. Try it on the studio's own apps, or log in and add your own GitHub repos.",
    href: "https://private.learnfromdata.ai/code/",
  },
  {
    slug: "rides",
    topic: "Travel",
    title: "Cycle Travels",
    blurb:
      "Every bike ride on one map, grouped into travels: distance, climbing and where you went. See the maker's own travels, or log in and upload your GPX files.",
    href: "https://private.learnfromdata.ai/rides/",
  },
];

// The web apps on the homepage, in this order. Every artifact and site page is listed (checked at
// build). Private apps (signed in only, such as Admin) are shown after PRIVATE_AFTER.
const order = [
  "neural-net", "dog-breeds", "llm", "budget", "israel-palestine", "dino-tree", "brain", "pregnancy", "health",
  "rides", "architecture", "usage", "code", "accounting",
];
export const PRIVATE_AFTER = "code";

const bySlug = new Map([...artifacts, ...sitePages].map((a) => [a.slug, a]));
const unlisted = [...bySlug.keys()].filter((slug) => !order.includes(slug));
if (unlisted.length) throw new Error(`Web apps not in the homepage order: ${unlisted.join(", ")}`);

export const webApps = order.map((slug) => {
  const item = bySlug.get(slug);
  if (!item) throw new Error(`The homepage order names an unknown web app: ${slug}`);
  return item;
});
