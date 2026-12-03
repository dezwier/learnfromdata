// Standalone data pages from ../artifacts/<slug>/, copied into public/artifacts/ at build
// time by scripts/sync-artifacts.mjs and served at /artifacts/<slug>/.
export type Artifact = {
  slug: string;
  title: string;
  summary: string;
  facts: { value: string; label: string }[];
  sources: string;
  /** Height used before the embedded page reports its own. */
  initialHeight: number;
};

export const artifacts: Artifact[] = [
  {
    slug: "budget",
    title: "European government budgets",
    summary:
      "Where the money comes from and where it goes, for every EU country plus Norway, Iceland, Switzerland and the UK. Pick a country and a category, then compare it with its neighbours over thirty years and across the map.",
    facts: [
      { value: "31", label: "countries + EU-27" },
      { value: "1995–2026", label: "years, incl. forecast" },
      { value: "26", label: "categories" },
    ],
    sources: "Eurostat government finance statistics and European Commission AMECO forecast",
    initialHeight: 1500,
  },
];
