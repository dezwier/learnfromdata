/** The Talivo page's card shop: what the page shows before (or without) the shop's API. */

/** The shop's API (the Talivo API): GET /api/v1/shop, POST /shop/checkout, /shop/waitlist. */
export const SHOP_API_BASE = (
  import.meta.env.PUBLIC_API_BASE_URL || "https://archipelago-production.up.railway.app"
).replace(/\/$/, "");

/** Shown as is until the API answers; the API's sets then replace price and availability. */
export const SHOP = {
  level: "A1.1",
  cards: 200,
  priceCents: 1999,
  shippingCents: 500,
  shipsWithinDays: 7,
  countries: "Belgium, the Netherlands and Luxembourg",
};

export const euros = (cents: number) => `€${(cents / 100).toFixed(2)}`;

export type CardFace = { name: string; front: string; back: string };

/** Real cards of the A1.1 set (Lithuanian ⇄ English), drawn by scripts/make-talivo-box.py. */
export const FLIP_CARDS: CardFace[] = [
  { name: "coffee", front: "Kava", back: "Coffee" },
  { name: "apple", front: "Obuolys", back: "Apple" },
  { name: "drink", front: "Gerti", back: "Drink" },
  { name: "bread", front: "Duona", back: "Bread" },
];

/** The CEFR packs, as boxes: A1.1 now, the next ones later. */
export const LEVELS: { level: string; words: string; now?: boolean }[] = [
  { level: "A1.1", words: "First words", now: true },
  { level: "A1.2", words: "Everyday basics" },
  { level: "A2", words: "Getting around" },
  { level: "B1", words: "Telling stories" },
  { level: "B2", words: "Holding your own" },
  { level: "C1", words: "Fine shades" },
];

/** Suggestions for the waitlist's language field; any language can be typed. */
export const WAITLIST_LANGUAGES = [
  "Lithuanian",
  "Dutch",
  "French",
  "German",
  "Spanish",
  "Italian",
  "Portuguese",
  "Polish",
  "Swedish",
  "Greek",
  "Turkish",
  "Arabic",
  "Amharic",
  "Japanese",
  "Korean",
  "Mandarin",
  "Latin",
];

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
