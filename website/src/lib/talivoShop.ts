/** The Talivo page's card shop: what the page shows before (or without) the shop's API. */

/** The shop's API (the Talivo API): GET /api/v1/shop, /shop/packs, POST /shop/checkout, /shop/waitlist. */
export const SHOP_API_BASE = (
  import.meta.env.PUBLIC_API_BASE_URL || "https://archipelago-production.up.railway.app"
).replace(/\/$/, "");

/** Shown as is until the API answers; the API's sets then replace price and availability. */
export const SHOP = {
  level: "A1.1",
  cards: 100,
  priceCents: 1999,
  shippingCents: 500,
  shipsWithinDays: 7,
  countries: "Belgium, the Netherlands and Luxembourg",
};

export const euros = (cents: number) => `€${(cents / 100).toFixed(2)}`;

/** A real card of the app: its image files (cards/<file>-front.jpg, -back.jpg), the word on each side
 * and their languages. */
export type CardFace = { file: string; front: string; back: string; language: string; native: string };

/** The example set on the page (the flat lay, the waitlist's language): drawn by scripts/make-talivo-box.py. */
export const EXAMPLE = { code: "it", language: "Italian", native: "English" };

/** The flip cards, two by two, each from another language's export: scripts/make-talivo-cards.py. */
export const FLIP_CARDS: CardFace[] = [
  { file: "it-cat", front: "Gatto", back: "Cat", language: "Italian", native: "English" },
  { file: "lt-dog", front: "Šuo", back: "Dog", language: "Lithuanian", native: "English" },
  { file: "am-coffee", front: "ቡና, Bunna", back: "Coffee", language: "Amharic", native: "English" },
  { file: "ja-tea", front: "お茶, Ocha", back: "Tea", language: "Japanese", native: "English" },
];

/** A pack of the app (A1.1, A1.2, ...): on the waitlist as is, when buying as a set in stock
 * (its sku, price and how many can be bought). */
export type ShopPack = { level: string; cards: number; sku?: string; priceCents?: number; max?: number };

/** The app's packs per CEFR level, as on 15 December 2026: until GET /api/v1/shop/packs answers. */
const PACKS_PER_LEVEL: [string, number][] = [["A1", 10], ["A2", 14], ["B1", 18], ["B2", 22], ["C1", 20], ["C2", 2]];
export const FALLBACK_PACKS: ShopPack[] = PACKS_PER_LEVEL.flatMap(([band, n]) =>
  Array.from({ length: n }, (_, i) => ({ level: `${band}.${i + 1}`, cards: 100 })),
);

/** A language as the app lists it (GET /api/v1/shop/languages): living, ancient or fictional. */
export type ShopLanguage = { code: string; name: string; category: string };

/** The picker's sections, in the app's order and with its names. */
export const LANGUAGE_SECTIONS: { category: string; label: string }[] = [
  { category: "living", label: "Living languages" },
  { category: "ancient", label: "Ancient languages" },
  { category: "fictional", label: "Fantasy languages" },
];

/** Until the API answers (or without it): a few of the app's languages. */
export const FALLBACK_LANGUAGES: ShopLanguage[] = [
  ["it", "Italian"], ["en", "English"], ["nl", "Dutch"], ["fr", "French"], ["de", "German"],
  ["es", "Spanish"], ["pt", "Portuguese"], ["lt", "Lithuanian"], ["pl", "Polish"], ["sv", "Swedish"],
  ["el", "Greek"], ["tr", "Turkish"], ["ar", "Arabic"], ["jp", "Japanese"], ["zh", "Chinese"],
].map(([code, name]) => ({ code, name, category: "living" }))
  .concat([
    { code: "la", name: "Latin", category: "ancient" },
    { code: "sa", name: "Sanskrit", category: "ancient" },
    { code: "ev", name: "Elvish (Sindarin)", category: "fictional" },
  ]);

/** The app's flag (or logo) for a language: public/work/talivo/flags, from scripts/sync-talivo-flags.py. */
export const flagUrl = (code: string) => `/work/talivo/flags/${code}.png`;
export const GLOBE_URL = "/work/talivo/flags/_globe.svg";

export const SHOP_FAQ: { q: string; a: string }[] = [
  {
    q: "When is the next batch?",
    a: "We print in small batches and the first one is gone. Join the waitlist and we mail you once when the next batch is ready. Nothing else.",
  },
  {
    q: "Which languages can I get?",
    a: "Each set pairs the language you learn with the one you speak: the word, its pronunciation, a meaning and an example on both sides. Tell us on the waitlist which language you want; the pairs asked for most are printed first.",
  },
  {
    q: "What does shipping cost?",
    a: `${euros(SHOP.shippingCents)} per order by post, to ${SHOP.countries}. We pack every box by hand and post it within ${SHOP.shipsWithinDays} days.`,
  },
  {
    q: "Can I send it back?",
    a: "Yes. You have 14 days after delivery to change your mind: send the set back unused in its box and we refund the set and the shipping.",
  },
  {
    q: "Do I need the app?",
    a: "No, the cards work on their own. The app has the same words with sound and brings them back just before you forget them, so the two go well together.",
  },
];
