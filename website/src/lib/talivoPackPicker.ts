/**
 * The pack dropdown (components/talivo/PackPicker.astro). "check": a tick per pack, for the
 * waitlist. "count": − and + per pack, up to what is in stock, for buying. Every pack is a set
 * of its own, at its own price.
 */
import { euros, type ShopPack } from "./talivoShop";

export type PackChoice = { pack: ShopPack; quantity: number };
export type PackPicker = { setPacks(packs: ShopPack[]): void; chosen(): PackChoice[] };

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> = {}) =>
  Object.assign(document.createElement(tag), props) as HTMLElementTagNameMap[K];

export function initPackPicker(root: HTMLElement, mode: "check" | "count", onChange: () => void = () => {}): PackPicker {
  const button = root.querySelector<HTMLButtonElement>("[data-pack-button]")!;
  const summary = root.querySelector<HTMLElement>("[data-pack-summary]")!;
  const pop = root.querySelector<HTMLElement>("[data-pack-pop]")!;
  const list = root.querySelector<HTMLUListElement>("[data-pack-list]")!;
  let packs: ShopPack[] = [];
  const counts = new Map<string, number>();

  const chosen = () =>
    packs.map((pack) => ({ pack, quantity: counts.get(pack.level) ?? 0 })).filter((c) => c.quantity > 0);

  const update = () => {
    const picked = chosen();
    summary.textContent =
      picked.map((c) => (c.quantity > 1 ? `${c.quantity} × ${c.pack.level}` : c.pack.level)).join(", ") ||
      "Choose packs";
    onChange();
  };

  const row = (pack: ShopPack) => {
    const li = el("li", { className: "tv-pack-option" });
    const name = el("span", { className: "tv-pack-level", textContent: pack.level });
    const meta = el("span", {
      className: "tv-pack-meta",
      textContent: mode === "count" && pack.priceCents ? euros(pack.priceCents) : `${pack.cards} cards`,
    });
    if (mode === "check") {
      const box = el("input", { type: "checkbox", checked: (counts.get(pack.level) ?? 0) > 0 });
      box.addEventListener("change", () => {
        counts.set(pack.level, box.checked ? 1 : 0);
        update();
      });
      const label = el("label");
      label.append(box, name, meta);
      li.append(label);
      return li;
    }
    const max = pack.max ?? 1;
    const out = el("output", { textContent: String(counts.get(pack.level) ?? 0) });
    const step = (by: number) => {
      const next = Math.max(0, Math.min(max, (counts.get(pack.level) ?? 0) + by));
      counts.set(pack.level, next);
      out.textContent = String(next);
      less.disabled = next === 0;
      more.disabled = next >= max;
      update();
    };
    const less = el("button", { type: "button", textContent: "−", ariaLabel: `One ${pack.level} less` });
    const more = el("button", { type: "button", textContent: "+", ariaLabel: `One ${pack.level} more` });
    less.addEventListener("click", () => step(-1));
    more.addEventListener("click", () => step(1));
    less.disabled = (counts.get(pack.level) ?? 0) === 0;
    more.disabled = (counts.get(pack.level) ?? 0) >= max;
    const stepper = el("span", { className: "tv-step" });
    stepper.append(less, out, more);
    li.append(name, meta, stepper);
    return li;
  };

  /** A heading per CEFR level (A1, A2, ...) once there is more than one. */
  const render = () => {
    list.innerHTML = "";
    const bandOf = (p: ShopPack) => p.level.split(".")[0];
    const many = new Set(packs.map(bandOf)).size > 1;
    let band = "";
    for (const pack of packs) {
      if (many && bandOf(pack) !== band) {
        band = bandOf(pack);
        list.append(el("li", { className: "tv-lang-section", textContent: band }));
      }
      list.append(row(pack));
    }
  };

  const close = (focusButton = false) => {
    pop.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (focusButton) button.focus();
  };
  button.addEventListener("click", () => {
    if (!pop.hidden) return close();
    pop.hidden = false;
    button.setAttribute("aria-expanded", "true");
    list.querySelector<HTMLElement>("input, button:not(:disabled)")?.focus();
  });
  pop.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      close(true);
    }
  });
  document.addEventListener("click", (event) => {
    if (!pop.hidden && !root.contains(event.target as Node)) close();
  });
  root.addEventListener("focusout", (event) => {
    if (!pop.hidden && !root.contains(event.relatedTarget as Node | null)) close();
  });

  const setPacks = (next: ShopPack[]) => {
    if (next.length === 0) return;
    const before = chosen().map((c) => c.pack.level);
    packs = next;
    counts.clear();
    // Keep what was picked; else start with the first pack.
    const keep = packs.filter((p) => before.includes(p.level));
    for (const p of keep.length ? keep : packs.slice(0, 1)) counts.set(p.level, 1);
    render();
    update();
  };

  return { setPacks, chosen };
}
