/**
 * The card shop in the browser (components/talivo/CardShop.astro). The page is static and says
 * "sold out"; this asks the shop's API what can be bought now and, when a set can, swaps the
 * waitlist for a buy button that goes to Stripe Checkout. Without an answer it stays sold out.
 * A set is one pack (A1.1, A1.2, ...) in one language pair; one checkout takes several.
 */
import { initLanguagePicker } from "./talivoLanguagePicker";
import { initPackPicker } from "./talivoPackPicker";
import { FALLBACK_LANGUAGES, FALLBACK_PACKS, euros, type ShopLanguage, type ShopPack } from "./talivoShop";

type ShopSet = {
  sku: string;
  level: string;
  title: string;
  learning_language: string;
  native_language: string;
  cards: number;
  price_cents: number;
  shipping_cents: number;
  ships_within_days: number;
  available: number;
};

const $ = <T extends Element>(root: Element, sel: string) => root.querySelector<T>(sel);

export function initShop(root: HTMLElement): void {
  const api = root.dataset.api ?? "";
  const status = $<HTMLParagraphElement>(root, "[data-shop-status]");
  const buy = $<HTMLFormElement>(root, "[data-shop-buy]");
  const wait = $<HTMLFormElement>(root, "[data-shop-wait]");
  const pairSelect = $<HTMLSelectElement>(root, "[data-shop-pair]");
  const say = (text: string) => {
    if (status) status.textContent = text;
  };
  const pickers = [...root.querySelectorAll<HTMLElement>("[data-lang-picker]")].map((el) =>
    initLanguagePicker(el, FALLBACK_LANGUAGES),
  );
  const waitPacks = initPackPicker($<HTMLElement>(wait!, "[data-pack-picker]")!, "check");
  waitPacks.setPacks(FALLBACK_PACKS);
  void fetch(`${api}/api/v1/shop/packs`)
    .then((res) => (res.ok ? res.json() : null))
    .then((body: { packs: ShopPack[] } | null) => waitPacks.setPacks(body?.packs ?? []))
    .catch(() => {
      /* A1.1 stays. */
    });
  void fetch(`${api}/api/v1/shop/languages`)
    .then((res) => (res.ok ? res.json() : null))
    .then((body: { languages: ShopLanguage[] } | null) => {
      for (const picker of pickers) picker.setLanguages(body?.languages ?? []);
    })
    .catch(() => {
      /* The short list stays. */
    });

  const buyButton = $<HTMLButtonElement>(root, "[data-shop-buy-button]");
  let shipping = 0;
  /** The price shown: the chosen packs together, or one pack's while none is chosen. */
  const total = () => {
    const picked = buyPacks.chosen();
    const sum = picked.reduce((cents, c) => cents + c.quantity * (c.pack.priceCents ?? 0), 0);
    const sets = picked.reduce((n, c) => n + c.quantity, 0);
    if (sets > 0) $(root, "[data-shop-price]")!.textContent = euros(sum);
    $(root, "[data-shop-per]")!.textContent = sets === 1 ? "1 pack" : sets > 1 ? `${sets} packs` : "per pack";
    $(root, "[data-shop-shipping]")!.textContent = euros(shipping);
    if (buyButton) buyButton.disabled = sets === 0;
  };
  const buyPacks = initPackPicker($<HTMLElement>(buy!, "[data-pack-picker]")!, "count", total);

  /** The pair's sets in stock, as packs to count. */
  const showPair = (sets: ShopSet[]) => {
    shipping = Math.max(0, ...sets.map((s) => s.shipping_cents));
    buyPacks.setPacks(
      sets.map((s) => ({ level: s.level, cards: s.cards, sku: s.sku, priceCents: s.price_cents, max: s.available })),
    );
  };

  /** The shop's API is not there (not deployed yet, or down): the contact form takes the wishes. */
  const noShop = () => {
    if (wait) wait.hidden = true;
    const note = $(root, "[data-shop-note]");
    if (note) {
      note.innerHTML = 'The first batch is gone. <a href="#contact">Write to us</a> and we tell you when the next one is ready.';
    }
  };

  void fetch(`${api}/api/v1/shop`)
    .then((res) => (res.ok ? res.json() : null))
    .then((body: { sets: ShopSet[] } | null) => {
      if (!body) return noShop();
      const sets = body.sets ?? [];
      const open = sets.filter((s) => s.available > 0);
      if (open.length === 0) return;
      const state = $(root, "[data-shop-state]")!;
      state.textContent = "In stock";
      state.className = "tv-pill tv-pill--in";
      $(root, "[data-shop-note]")!.textContent = `Packed by hand and posted within ${open[0].ships_within_days} days.`;
      const pairOf = (s: ShopSet) => `${s.learning_language}-${s.native_language}`;
      const pairs = [...new Map(open.map((s) => [pairOf(s), s])).values()];
      const inPair = (pair: string) => open.filter((s) => pairOf(s) === pair);
      if (pairSelect) {
        pairSelect.innerHTML = "";
        // "A1.1 · Lithuanian for English speakers" -> "Lithuanian for English speakers"
        for (const s of pairs) pairSelect.add(new Option(s.title.split(" · ").slice(1).join(" · ") || s.title, pairOf(s)));
        pairSelect.addEventListener("change", () => showPair(inPair(pairSelect.value)));
      }
      showPair(inPair(pairOf(pairs[0])));
      if (buy) buy.hidden = false;
      if (wait) wait.hidden = true;
    })
    .catch(noShop);

  buy?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $<HTMLButtonElement>(buy, "button[type=submit]");
    if (button) button.disabled = true;
    say("Opening the secure payment page…");
    const items = buyPacks.chosen().map((c) => ({ sku: c.pack.sku, quantity: c.quantity }));
    try {
      const res = await fetch(`${api}/api/v1/shop/checkout`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items,
          // One set: also as the API before several sets per order took it.
          ...(items.length === 1 ? items[0] : {}),
        }),
      });
      const body = await res.json().catch(() => ({}));
      if (res.ok && body.url) {
        window.location.href = body.url;
        return;
      }
      say(body?.detail?.message ?? "Could not start the payment. Please try again in a moment.");
    } catch {
      say("Could not reach the shop. Please try again in a moment.");
    }
    if (button) button.disabled = false;
  });

  wait?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(wait);
    const button = $<HTMLButtonElement>(wait, "button[type=submit]");
    if (button) button.disabled = true;
    say("Saving…");
    try {
      const res = await fetch(`${api}/api/v1/shop/waitlist`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: String(data.get("email") ?? "").trim(),
          wish: [pickers[0]?.name() ?? "", waitPacks.chosen().map((c) => c.pack.level).join(", ")]
            .filter(Boolean)
            .join(" · "),
          honeypot: String(data.get("company") ?? ""),
        }),
      });
      if (!res.ok) throw new Error(String(res.status));
      wait.reset();
      say("You're on the list. We mail you once, when the next batch is ready.");
    } catch {
      say("Could not save that right now. Please try again in a moment.");
    } finally {
      if (button) button.disabled = false;
    }
  });
}
