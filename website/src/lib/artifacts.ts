// Standalone data pages from ../artifacts/<slug>/, copied into public/artifacts/ at build
// time by scripts/sync-artifacts.mjs and served full screen at /artifacts/<slug>/.
// Thumbnails: python3 scripts/shoot-artifact-thumbs.py (needs a running preview server).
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
];
