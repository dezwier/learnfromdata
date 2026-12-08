// Phones: the top bar is attached to the content. Scrolling down it moves up out of sight with
// the content, pixel for pixel; scrolling back it comes down again the same way. Let go halfway
// and it settles fully in or out. On every page: the page itself, or an app in a frame (all frames
// are on this origin, so their scrolling is seen here too, whatever element scrolls in them).
//
// The bar's offset is --bar-y (0: in place, minus its height: gone). Nothing is resized while a
// scroll runs, so it keeps its momentum. On a full-screen page the app's frame moves with the bar:
// - an app that says it can (a first {type: "lfd-chrome"} message, Accounting) gets a frame the
//   whole screen tall for good, and is told how much of the bar shows ({type: "lfd-chrome-h"},
//   visible) to keep its own bottom in sight while the bar pushes the frame's bottom off screen;
// - any other frame is made the whole screen tall as soon as a finger touches it (before a scroll
//   starts, so no momentum is cut) and fitted back to the room left once the scroll is over.

const NARROW = "(max-width: 900px)";
const QUIET_MS = 160; // no scroll for this long, and no finger down: the scroll is over
const SETTLE_MS = 200;

export function topBar(): void {
  const root = document.documentElement;
  const header = document.querySelector<HTMLElement>(".site-header");
  if (!header) return;
  const narrow = matchMedia(NARROW);
  const main = document.querySelector<HTMLElement>(".fill-main");
  const frames = () => [...document.querySelectorAll<HTMLIFrameElement>(".fill-main iframe")];
  const sliders = new Set<Window>(); // frames whose app keeps its own bottom in sight
  let offset = 0; // 0 .. -barHeight()
  let lastY = 0; // scrollTop of the scroller that moved last
  let touching = false;
  let quiet = 0;

  const barHeight = () => header.offsetHeight;
  const setHeight = () => root.style.setProperty("--header-h", `${barHeight()}px`);
  setHeight();

  const tell = () => {
    const msg = { type: "lfd-chrome-h", height: barHeight(), visible: barHeight() + offset };
    for (const w of sliders) w.postMessage(msg, location.origin);
  };
  const menuOpen = () => !!header.querySelector('[aria-expanded="true"]');
  const move = (y: number) => {
    const next = !narrow.matches || menuOpen() ? 0 : Math.round(y);
    if (next === offset) return;
    offset = next;
    root.style.setProperty("--bar-y", `${offset}px`);
    tell();
  };
  // The room a fill frame leaves for the bar: changed only when no scroll is running.
  const room = (full: boolean) =>
    root.style.setProperty("--bar-room", full ? "0px" : "var(--header-h, 4.3rem)");

  // The scroll is over: a bar caught halfway settles in or out, the frame is fitted.
  const rest = () => {
    if (touching) return later();
    const h = barHeight();
    if (offset < 0 && offset > -h) {
      root.classList.add("bar-settle");
      move(offset > -h / 2 ? 0 : Math.max(-h, -lastY));
      // Fitted once the bar is settled, or an empty strip would show below the frame meanwhile.
      setTimeout(() => {
        root.classList.remove("bar-settle");
        if (!touching) room(offset <= -h);
      }, SETTLE_MS);
      return;
    }
    room(offset <= -h);
  };
  const later = () => {
    clearTimeout(quiet);
    quiet = window.setTimeout(rest, QUIET_MS);
  };

  // One rule for every scroller: the bar moves by what the content moved, never further down
  // than in place, never further up than gone, and near the top no more than was scrolled.
  const last = new WeakMap<object, number>();
  const onScroll = (el: Element) => {
    later();
    const y = el.scrollTop;
    const dy = y - (last.get(el) ?? 0); // a scroller not seen yet started at the top
    last.set(el, y);
    lastY = Math.max(0, y);
    // At the bottom, a frame that grows pulls scrollTop back: that is no scroll up.
    if (dy < 0 && y + el.clientHeight >= el.scrollHeight - 2) return;
    const h = barHeight();
    move(Math.min(0, Math.max(-h, -lastY, offset - dy)));
  };
  const listen = (doc: Document, framed = false) => {
    if (framed && main) {
      doc.addEventListener(
        "touchstart",
        () => {
          touching = true;
          if (narrow.matches) room(true);
          later();
        },
        { capture: true, passive: true },
      );
      const up = () => {
        touching = false;
        later();
      };
      doc.addEventListener("touchend", up, { capture: true, passive: true });
      doc.addEventListener("touchcancel", up, { capture: true, passive: true });
    }
    doc.addEventListener(
      "scroll",
      (e) => {
        const t = e.target;
        onScroll(t instanceof Element ? t : (doc.scrollingElement ?? doc.documentElement));
      },
      { capture: true, passive: true },
    );
  };

  listen(document);
  const watchFrame = (frame: HTMLIFrameElement) => {
    try {
      const doc = frame.contentDocument; // null or a throw for a frame on another origin
      if (doc && doc.URL !== "about:blank") listen(doc, true);
    } catch {
      /* not ours to watch */
    }
  };
  for (const frame of frames()) {
    frame.addEventListener("load", () => {
      move(0);
      watchFrame(frame);
    });
    watchFrame(frame);
  }

  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin || e.data?.type !== "lfd-chrome" || !e.source) return;
    if (!frames().some((f) => f.contentWindow === e.source)) return;
    const w = e.source as Window;
    if (!sliders.has(w)) {
      sliders.add(w);
      main?.setAttribute("data-slides", "");
    }
    tell();
  });

  // Opening the menu brings the bar back.
  header.addEventListener("click", () => setTimeout(() => menuOpen() && move(0)));

  window.addEventListener("resize", () => {
    setHeight();
    if (!narrow.matches) move(0);
    room(offset <= -barHeight());
    tell();
  });
  room(false);
}
