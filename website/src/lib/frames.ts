// Client helpers for pages that show apps in iframes under the site's top bar (App Monitoring,
// Admin): fill the viewport under the header, and pass the light/dark choice into every frame.

export const theme = (): "light" | "dark" =>
  document.documentElement.dataset.theme === "dark" ? "dark" : "light";

export function fillUnderHeader(): void {
  const header = document.querySelector<HTMLElement>(".site-header");
  const set = () => header && document.documentElement.style.setProperty("--header-h", `${header.offsetHeight}px`);
  set();
  window.addEventListener("resize", set);
}

export function followTheme(frames: HTMLIFrameElement[]): void {
  const send = (frame: HTMLIFrameElement) =>
    frame.contentWindow?.postMessage({ type: "lfd-theme", theme: theme() }, location.origin);
  for (const frame of frames) frame.addEventListener("load", () => send(frame));
  new MutationObserver(() => frames.forEach(send)).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
}

/** Load a frame (its data-src, with the theme) the first time it is shown. */
export function loadFrame(frame: HTMLIFrameElement | null | undefined): void {
  if (!frame || frame.src) return;
  const src = frame.dataset.src ?? "";
  frame.src = `${src}${src.includes("?") ? "&" : "?"}theme=${theme()}`;
}
