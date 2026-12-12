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

/** The width below which a full-screen page lets the page scroll, not its frames (BaseLayout flow). */
export const narrowScreen = (): MediaQueryList => matchMedia("(max-width: 900px)");

/**
 * Phones, on a page with BaseLayout flow: the page itself scrolls, not the frames. iOS gave a swipe
 * to the page while a frame that scrolled itself was still settling, so for its first seconds the
 * frame did not move. Each frame says how tall its content is ({type: "lfd-height", height}) and is
 * made that tall; it is told whether this is on and which part of it is on screen, below the site's
 * top bar ({type: "lfd-view", flow, top, height}, in the frame's own pixels), for what it keeps in
 * sight there (Admin's dialogs). Wider screens: the frames fill the page and scroll themselves.
 */
export function flowFrames(frames: HTMLIFrameElement[]): void {
  const narrow = narrowScreen();
  const header = document.querySelector<HTMLElement>(".site-header");
  const fit = (frame: HTMLIFrameElement) => {
    const h = Number(frame.dataset.contentH);
    frame.style.height = narrow.matches && h > 0 ? `${h}px` : "";
  };
  const tell = (frame: HTMLIFrameElement) => {
    const r = frame.getBoundingClientRect();
    const covered = Math.max(0, header?.getBoundingClientRect().bottom ?? 0);
    const from = Math.max(r.top, covered);
    const msg = {
      type: "lfd-view",
      flow: narrow.matches,
      top: Math.round(from - r.top),
      height: Math.round(Math.max(0, Math.min(r.bottom, window.innerHeight) - from)),
    };
    frame.contentWindow?.postMessage(msg, location.origin);
  };
  let queued = false;
  const tellAll = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      frames.forEach(tell);
    });
  };
  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin || e.data?.type !== "lfd-height") return;
    const frame = frames.find((f) => f.contentWindow === e.source);
    if (!frame) return;
    frame.dataset.contentH = String(e.data.height);
    fit(frame);
    tellAll();
  });
  window.addEventListener("scroll", tellAll, { passive: true });
  window.addEventListener("resize", tellAll);
  header?.addEventListener("transitionend", tellAll); // the top bar settling in or out
  narrow.addEventListener("change", () => {
    frames.forEach(fit);
    tellAll();
  });
  for (const frame of frames) frame.addEventListener("load", () => tell(frame));
}
