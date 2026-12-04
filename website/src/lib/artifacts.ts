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
  facts: { value: string; label: string }[];
  thumb: { light: string; dark: string };
};

export const artifacts: Artifact[] = [
  {
    slug: "budget",
    topic: "Public finance",
    title: "European government budgets",
    blurb:
      "Where the money comes from and where it goes, for 31 European countries. Compare a category with the neighbours over thirty years, and across the map.",
    facts: [
      { value: "31", label: "countries" },
      { value: "1995–2026", label: "" },
    ],
    thumb: { light: "/work/artifacts/budget-light.jpg", dark: "/work/artifacts/budget-dark.jpg" },
  },
  {
    slug: "neural-net",
    topic: "Machine learning",
    title: "How a neural network learns",
    blurb:
      "A small network learning live in your browser. Open it up layer by layer: one neuron, one matrix multiplication, and backpropagation stepping every weight downhill.",
    facts: [
      { value: "4", label: "datasets" },
      { value: "Live", label: "training" },
    ],
    thumb: { light: "/work/artifacts/neural-net-light.jpg", dark: "/work/artifacts/neural-net-dark.jpg" },
  },
  {
    slug: "israel-palestine",
    topic: "History",
    title: "Israel and Palestine: a century in numbers",
    blurb:
      "A timeline of the major events since 1917, how the land has been divided from the 1947 UN plan to today, and the toll of every war on both sides.",
    facts: [
      { value: "1917–2026", label: "" },
      { value: "48", label: "events" },
    ],
    thumb: { light: "/work/artifacts/israel-palestine-light.jpg", dark: "/work/artifacts/israel-palestine-dark.jpg" },
  },
];
