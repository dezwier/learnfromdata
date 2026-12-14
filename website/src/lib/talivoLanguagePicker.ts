/**
 * A language picker like the app's: flags (or logos), the app's sections (living, ancient,
 * fantasy) and a search box. Markup: components/talivo/LanguagePicker.astro; the chosen code is
 * in its hidden input, the name in `data-name` on the picker.
 */
import { GLOBE_URL, LANGUAGE_SECTIONS, flagUrl, type ShopLanguage } from "./talivoShop";

export type LanguagePicker = { setLanguages(languages: ShopLanguage[]): void; name(): string };

/** A category the picker has no section for (a new one in the app) goes with the living languages. */
const sectionOf = (lang: ShopLanguage) =>
  LANGUAGE_SECTIONS.some((s) => s.category === lang.category) ? lang.category : "living";

const flag = (code: string) => {
  const img = document.createElement("img");
  img.className = "tv-flag";
  img.alt = "";
  img.width = 24;
  img.src = flagUrl(code);
  img.addEventListener("error", () => (img.src = GLOBE_URL), { once: true });
  return img;
};

export function initLanguagePicker(root: HTMLElement, languages: ShopLanguage[]): LanguagePicker {
  const input = root.querySelector<HTMLInputElement>("[data-lang-value]")!;
  const button = root.querySelector<HTMLButtonElement>("[data-lang-button]")!;
  const pop = root.querySelector<HTMLElement>("[data-lang-pop]")!;
  const search = root.querySelector<HTMLInputElement>("[data-lang-search]")!;
  const list = root.querySelector<HTMLUListElement>("[data-lang-list]")!;
  const id = list.id;
  let all = languages;
  let options: HTMLLIElement[] = [];
  let active = -1;

  const choose = (lang: ShopLanguage) => {
    input.value = lang.code;
    root.dataset.name = lang.name;
    button.querySelector("[data-lang-name]")!.textContent = lang.name;
    button.querySelector(".tv-flag")?.replaceWith(flag(lang.code));
  };

  const highlight = (index: number) => {
    options[active]?.classList.remove("is-active");
    active = Math.max(0, Math.min(index, options.length - 1));
    const option = options[active];
    if (!option) return search.removeAttribute("aria-activedescendant");
    option.classList.add("is-active");
    search.setAttribute("aria-activedescendant", option.id);
    option.scrollIntoView({ block: "nearest" });
  };

  const render = () => {
    const query = search.value.trim().toLowerCase();
    const shown = all.filter((l) => !query || l.name.toLowerCase().includes(query) || l.code === query);
    list.innerHTML = "";
    options = [];
    for (const section of LANGUAGE_SECTIONS) {
      const group = shown
        .filter((l) => sectionOf(l) === section.category)
        .sort((a, b) => a.name.localeCompare(b.name));
      if (group.length === 0) continue;
      const head = document.createElement("li");
      head.className = "tv-lang-section";
      head.setAttribute("role", "presentation");
      head.textContent = section.label;
      list.append(head);
      for (const lang of group) {
        const li = document.createElement("li");
        li.id = `${id}-${lang.code}`;
        li.className = "tv-lang-option";
        li.setAttribute("role", "option");
        li.setAttribute("aria-selected", String(lang.code === input.value));
        li.append(flag(lang.code), Object.assign(document.createElement("span"), { textContent: lang.name }));
        li.addEventListener("mousedown", (event) => event.preventDefault());
        li.addEventListener("click", () => {
          choose(lang);
          close(true);
        });
        list.append(li);
        options.push(li);
      }
    }
    if (options.length === 0) {
      const none = document.createElement("li");
      none.className = "tv-lang-none";
      none.textContent = "No language by that name yet.";
      list.append(none);
    }
    active = -1;
    const selected = options.findIndex((o) => o.getAttribute("aria-selected") === "true");
    highlight(query ? 0 : Math.max(0, selected));
  };

  const open = () => {
    pop.hidden = false;
    button.setAttribute("aria-expanded", "true");
    search.value = "";
    render();
    search.focus();
  };
  const close = (focusButton = false) => {
    pop.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (focusButton) button.focus();
  };

  button.addEventListener("click", () => (pop.hidden ? open() : close()));
  button.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" && pop.hidden) {
      event.preventDefault();
      open();
    }
  });
  search.addEventListener("input", render);
  search.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      highlight(active + (event.key === "ArrowDown" ? 1 : -1));
    } else if (event.key === "Enter") {
      event.preventDefault();
      options[active]?.click();
    } else if (event.key === "Escape") {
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

  const setLanguages = (next: ShopLanguage[]) => {
    if (next.length === 0) return;
    all = next;
    const current = all.find((l) => l.code === input.value);
    if (current) choose(current);
    if (!pop.hidden) render();
  };
  setLanguages(languages);
  return { setLanguages, name: () => root.dataset.name ?? input.value };
}
