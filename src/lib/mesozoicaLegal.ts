export const MESOZOICA_LEGAL_PAGES = [
  { slug: "privacy", file: "privacy-policy.md", title: "Privacy Policy" },
  { slug: "terms", file: "terms-and-conditions.md", title: "Terms and Conditions" },
  { slug: "delete-account", file: "delete-account.md", title: "Delete account" },
  { slug: "delete-data", file: "delete-data.md", title: "Delete data" },
] as const;

export type MesozoicaLegalSlug = (typeof MESOZOICA_LEGAL_PAGES)[number]["slug"];
