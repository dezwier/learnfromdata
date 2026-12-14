/**
 * The card shop in the browser (components/talivo/CardShop.astro). The page is static and says
 * "sold out"; this asks the shop's API what can be bought now and, when a set can, swaps the
 * waitlist for a buy button that goes to Stripe Checkout. Without an answer it stays sold out.
 */
import { initLanguagePicker } from "./talivoLanguagePicker";
import { FALLBACK_LANGUAGES, euros, type ShopLanguage } from "./talivoShop";

type ShopSet = {
  sku: string;
  level: string;
  title: string;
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
  const setSelect = $<HTMLSelectElement>(root, "[data-shop-set]");
  const qtySelect = $<HTMLSelectElement>(root, "[data-shop-qty]");
  const say = (text: string) => {
    if (status) status.textContent = text;
  };
  const pickers = [...root.querySelectorAll<HTMLElement>("[data-lang-picker]")].map((el) =>
    initLanguagePicker(el, FALLBACK_LANGUAGES),
  );
  void fetch(`${api}/api/v1/shop/languages`)
    .then((res) => (res.ok ? res.json() : null))
    .then((body: { languages: ShopLanguage[] } | null) => {
      for (const picker of pickers) picker.setLanguages(body?.languages ?? []);
    })
    .catch(() => {
      /* The short list stays. */
    });


  const show = (set: ShopSet | undefined) => {
    if (!set) return;
    $(root, "[data-shop-price]")!.textContent = euros(set.price_cents);
    $(root, "[data-shop-shipping]")!.textContent = euros(set.shipping_cents);
    if (qtySelect) {
      qtySelect.innerHTML = "";
      for (let n = 1; n <= Math.max(1, set.available); n += 1) qtySelect.add(new Option(String(n), String(n)));
    }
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
      document.querySelectorAll(".tv-level--now .tv-level-tag").forEach((t) => (t.textContent = "Available"));
      if (setSelect) {
        setSelect.innerHTML = "";
        for (const s of open) setSelect.add(new Option(s.title, s.sku));
        setSelect.addEventListener("change", () => show(open.find((s) => s.sku === setSelect.value)));
      }
      show(open[0]);
      if (buy) buy.hidden = false;
      if (wait) wait.hidden = true;
    })
    .catch(noShop);

  buy?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $<HTMLButtonElement>(buy, "button[type=submit]");
    if (button) button.disabled = true;
    say("Opening the secure payment page…");
    try {
      const res = await fetch(`${api}/api/v1/shop/checkout`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku: setSelect?.value, quantity: Number(qtySelect?.value ?? 1) }),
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
          email: String(data.get("email") ?? ""),
          wish: pickers.length === 2 ? `${pickers[0].name()} for ${pickers[1].name()} speakers` : "",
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
