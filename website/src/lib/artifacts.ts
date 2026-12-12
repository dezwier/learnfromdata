// Standalone data pages from ../artifacts/<slug>/, copied into public/artifacts/ at build
// time by scripts/sync-artifacts.mjs and served full screen at /artifacts/<slug>/.
// Thumbnails: python3 scripts/shoot-artifact-thumbs.py (needs a running preview server).
// Changes on every build: appended to artifact URLs so a deploy is never hidden by a cached copy.
export const BUILD = Date.now().toString(36);

export type Artifact = {
  slug: string;
  topic: string;
  title: string;
  blurb: string;
  thumb: { light: string; dark: string };
  /** A page of the site itself rather than an artifact (no /artifacts/<slug>/ page). */
  href?: string;
};

export const artifacts: Artifact[] = [
  {
    slug: "budget",
    topic: "Public finance",
    title: "Government Budgets",
    blurb:
      "Where the money comes from and where it goes, for 31 European countries. Compare a category with the neighbours over thirty years, and across the map.",
    thumb: { light: "/work/artifacts/budget-light.jpg", dark: "/work/artifacts/budget-dark.jpg" },
  },
  {
    slug: "neural-net",
    topic: "Machine learning",
    title: "Neural Networks",
    blurb:
      "A small network learning live in your browser. Open it up layer by layer: one neuron, one matrix multiplication, and backpropagation stepping every weight downhill.",
    thumb: { light: "/work/artifacts/neural-net-light.jpg", dark: "/work/artifacts/neural-net-dark.jpg" },
  },
  {
    slug: "dog-breeds",
    topic: "Machine learning",
    title: "Dog Breeds",
    blurb:
      "Show it a dog and a conv net names the breed, then shows you what gave it away. See how two networks were trained on 20,000 photos, one from scratch and one standing on ImageNet's shoulders, and get the code to train your own.",
    thumb: { light: "/work/artifacts/dog-breeds-light.jpg", dark: "/work/artifacts/dog-breeds-dark.jpg" },
  },
  {
    slug: "llm",
    topic: "Machine learning",
    title: "Large Language Models",
    blurb:
      "A tiny language model learning in your browser. Build up from there: tokens, embeddings, attention, the transformer block, temperature, and how a text predictor becomes an assistant.",
    thumb: { light: "/work/artifacts/llm-light.jpg", dark: "/work/artifacts/llm-dark.jpg" },
  },
  {
    slug: "israel-palestine",
    topic: "History",
    title: "Palestine and Israel",
    blurb:
      "A timeline of the major events since 1917, how the land has been divided from the 1947 UN plan to today, and the toll of every war on both sides.",
    thumb: { light: "/work/artifacts/israel-palestine-light.jpg", dark: "/work/artifacts/israel-palestine-dark.jpg" },
  },
  {
    slug: "dino-tree",
    topic: "Natural history",
    title: "Tree of Dinosaurs",
    blurb:
      "Every dinosaur genus in Mesozoica's catalogue on one family tree, set against 170 million years. Open a family, meet who lived side by side, and watch them rise and fall.",
    thumb: { light: "/work/artifacts/dino-tree-light.jpg", dark: "/work/artifacts/dino-tree-dark.jpg" },
  },
  {
    slug: "pregnancy",
    topic: "Health",
    title: "From Conception to Birth",
    blurb:
      "Forty weeks on one scroll: watch the baby grow from a single cell to a newborn, with what changes in your body, the scans and tests, what to eat and avoid, and when to call.",
    thumb: { light: "/work/artifacts/pregnancy-light.jpg", dark: "/work/artifacts/pregnancy-dark.jpg" },
  },
  {
    slug: "architecture",
    topic: "Software",
    title: "Anatomy of an App",
    blurb:
      "The nine questions every app answers, on one diagram: what each building block does, what passes between them, and how a single tap travels through the whole system.",
    thumb: { light: "/work/artifacts/architecture-light.jpg", dark: "/work/artifacts/architecture-dark.jpg" },
  },
  {
    slug: "health",
    topic: "Health",
    title: "Health Viewer",
    blurb:
      "Open your Apple Health export and see it as charts: heart rate, HRV, breathing, temperature and oxygen; steps, calories and workouts; and how long and how well you sleep. Try it on the maker's own data, or log in and open your own: it never leaves the browser.",
    thumb: { light: "/work/artifacts/health-light.jpg", dark: "/work/artifacts/health-dark.jpg" },
  },
];

// Pages of the site shown among the web apps, after the artifacts.
// Thumbnails: screenshots of App Monitoring at learnfromdata.ai/monitoring/app/?theme=...
export const sitePages: Artifact[] = [
  {
    slug: "accounting",
    topic: "Finance",
    title: "Accounting",
    blurb:
      "Results, bank, invoices and automatic checks on your Yuki books. Try it on a demo company, or log in and connect your own Yuki.",
    thumb: { light: "", dark: "" },
    href: "https://private.learnfromdata.ai/accounting/",
  },
  {
    slug: "usage",
    topic: "Studio",
    title: "App Monitoring",
    blurb:
      "Keep an eye on every app in the studio: live CPU, memory, storage and traffic on its hosting, the AI models it calls, and what each one costs this month.",
    thumb: { light: "/work/artifacts/usage-light.jpg", dark: "/work/artifacts/usage-dark.jpg" },
    href: "/monitoring/all/",
  },
  {
    slug: "code",
    topic: "Studio",
    title: "Code Analysis",
    blurb:
      "Keep vibe-coded codebases in shape: lines of code over time, dead code, duplication and the longest files. Try it on the studio's own apps, or log in and add your own GitHub repos.",
    thumb: { light: "", dark: "" },
    href: "https://private.learnfromdata.ai/code/",
  },
  {
    slug: "rides",
    topic: "Travel",
    title: "Ride Map",
    blurb:
      "Every bike ride on one map, grouped into travels: distance, climbing and where you went. See the maker's own travels, or log in and upload your GPX files.",
    thumb: { light: "", dark: "" },
    href: "https://private.learnfromdata.ai/rides/",
  },
];

// The web apps on the homepage, in groups that belong together. Every artifact and site page
// is in exactly one group (checked at build). Private apps (signed in only, such as Admin) join
// the group marked `private`.
const groups: { title: string; note: string; slugs: string[]; private?: boolean }[] = [
  { title: "Artificial intelligence", note: "How machines learn, see and write", slugs: ["neural-net", "dog-breeds", "llm"] },
  { title: "Society and history", note: "Money, borders and wars", slugs: ["budget", "israel-palestine"] },
  { title: "Life and nature", note: "From dinosaurs to a newborn to your own heartbeat", slugs: ["dino-tree", "pregnancy", "health"] },
  { title: "App building", note: "How apps are made, watched and kept in shape", slugs: ["architecture", "usage", "code"], private: true },
  { title: "Business", note: "Your books, read and checked", slugs: ["accounting"] },
  { title: "Travel", note: "Every ride on one map", slugs: ["rides"] },
];

const bySlug = new Map([...artifacts, ...sitePages].map((a) => [a.slug, a]));
const grouped = groups.flatMap((g) => g.slugs);
const ungrouped = [...bySlug.keys()].filter((slug) => !grouped.includes(slug));
if (ungrouped.length) throw new Error(`Web apps in no homepage group: ${ungrouped.join(", ")}`);

export const webAppGroups = groups.map((g) => ({
  title: g.title,
  note: g.note,
  private: !!g.private,
  items: g.slugs.map((slug) => {
    const item = bySlug.get(slug);
    if (!item) throw new Error(`Homepage group "${g.title}" names an unknown web app: ${slug}`);
    return item;
  }),
}));
