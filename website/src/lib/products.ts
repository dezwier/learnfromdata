export type ProductId = "talivo" | "mesozoica";

export type PromoBlock = {
  kicker: string;
  title: string;
  body: string;
};

export type LegalPage = {
  slug: string;
  file: string;
  title: string;
};

export const TALIVO_LEGAL_PAGES: LegalPage[] = [
  { slug: "privacy", file: "privacy-policy.md", title: "Privacy Policy" },
  { slug: "terms", file: "terms-and-conditions.md", title: "Terms and Conditions" },
  { slug: "community", file: "community-guidelines.md", title: "Community Guidelines" },
  { slug: "delete-account", file: "delete-account.md", title: "Delete account" },
  { slug: "delete-data", file: "delete-data.md", title: "Delete data" },
  { slug: "shop-terms", file: "shop-terms.md", title: "Shop terms" },
];

export const MESOZOICA_LEGAL_PAGES: LegalPage[] = [
  { slug: "privacy", file: "privacy-policy.md", title: "Privacy Policy" },
  { slug: "terms", file: "terms-and-conditions.md", title: "Terms and Conditions" },
  { slug: "delete-account", file: "delete-account.md", title: "Delete account" },
  { slug: "delete-data", file: "delete-data.md", title: "Delete data" },
];

export const CYCLETRAVELS_LEGAL_PAGES: LegalPage[] = [
  { slug: "privacy", file: "privacy-policy.md", title: "Privacy Policy" },
  { slug: "terms", file: "terms-and-conditions.md", title: "Terms and Conditions" },
  { slug: "delete-account", file: "delete-account.md", title: "Delete account" },
  { slug: "delete-data", file: "delete-data.md", title: "Delete data" },
];

export const ENCYCLOPIA_LEGAL_PAGES: LegalPage[] = [
  { slug: "privacy", file: "privacy-policy.md", title: "Privacy Policy" },
  { slug: "terms", file: "terms-and-conditions.md", title: "Terms and Conditions" },
  { slug: "delete-account", file: "delete-account.md", title: "Delete account" },
  { slug: "delete-data", file: "delete-data.md", title: "Delete data" },
];

export const talivoPromo: PromoBlock[] = [
  {
    kicker: "Capture",
    title: "Cards from your own world",
    body: "Turn a photo, a sign, a quote, or a dinner conversation into a card you will actually remember. The example is yours, so the language sticks to a real moment.",
  },
  {
    kicker: "Pronounce",
    title: "Hear it, then keep it",
    body: "Every card can carry audio and IPA, so you learn how a word sounds — not only how it looks. Review with your voice when you want to check yourself.",
  },
  {
    kicker: "Languages",
    title: "115+ languages, 30 scripts",
    body: "From daily languages to Latin and Sanskrit. Talivo follows the writing system you need instead of flattening everything into one alphabet.",
  },
  {
    kicker: "Review",
    title: "Spaced repetition that waits for you",
    body: "Leitner bins bring cards back when you are about to forget them. Build topic decks, follow a course, or talk through examples with the in-app agent.",
  },
];

export const mesozoicaPromo: PromoBlock[] = [
  {
    kicker: "Walk",
    title: "Find fossils where you walk",
    body: "The map is the field notebook. Nearby archive sites and generated field sites appear as you move, so a walk becomes a survey instead of a list of pins.",
  },
  {
    kicker: "Sites",
    title: "Real strata, generated prospects",
    body: "Document Cretaceous marl, sandstone, and other localities from the archive, or open a generated field site that still follows the geology underfoot.",
  },
  {
    kicker: "Catalogs",
    title: "Dinosaurs and fossils, museum-grade",
    body: "Collect species and specimens with the same care as a collections database: reconstructions, identifications, and the finds that belong to you.",
  },
  {
    kicker: "Science",
    title: "Tools, trees, and a career",
    body: "Use field tools, read a cladogram as a map of kinship, and progress a scientific career — the collection is grounded in phylogeny, not a loot table.",
  },
];
