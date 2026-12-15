/**
 * The admin is served at private.learnfromdata.ai/admin/<app>/app/, behind the site's login
 * (Sign in with Google, admins only); its nginx adds each app's API credentials. So the admin
 * has no login screen and sends no token or key of its own. It sits in an iframe under the
 * site's top bar and follows the site's light/dark theme. `npm run dev` runs it on its own.
 */
export const GATEWAY = !import.meta.env.DEV

export type SiteTheme = 'light' | 'dark'

type LfdMessage = { type?: string; theme?: string; flow?: boolean; top?: number; height?: number }

/**
 * On a phone the site's page scrolls, not this frame (website lib/frames.ts flowFrames): iOS would
 * not scroll a frame that is still settling. The frame is made as tall as the app, which it says
 * here, now and whenever that changes.
 */
function reportHeight(): void {
  const root = document.documentElement
  let sent = 0
  const tell = () => {
    const height = Math.ceil(root.getBoundingClientRect().height)
    if (height === sent || !height) return
    sent = height
    window.parent.postMessage({ type: 'lfd-height', height }, window.location.origin)
  }
  new ResizeObserver(tell).observe(root)
  // Once more when loaded, in case the site's page was not listening yet the first time.
  window.addEventListener('load', () => {
    sent = 0
    tell()
  })
}

/**
 * The site says whether the page scrolls (flow) and which part of the frame is on screen: what is
 * fixed to the screen (the dialogs) is kept there (themes.css :root.lfd-flow).
 */
function view({ flow, top = 0, height = 0 }: LfdMessage): void {
  const root = document.documentElement
  root.classList.toggle('lfd-flow', !!flow)
  root.style.setProperty('--lfd-view-top', `${top}px`)
  root.style.setProperty('--lfd-view-h', `${height}px`)
}

/** Embedded in the site's page (same origin): take its theme, now and on every toggle. */
export function bootstrapEmbed(apply: (theme: SiteTheme) => void): boolean {
  const framed = window.parent !== window
  if (!GATEWAY && !framed) return false
  document.documentElement.classList.add('lfd-embed')
  // The site's font.
  const font = document.createElement('link')
  font.rel = 'stylesheet'
  font.href = 'https://fonts.googleapis.com/css2?family=Outfit:wght@380;500;600&display=swap'
  document.head.append(font)
  const asked = new URLSearchParams(window.location.search).get('theme')
  apply(asked === 'light' ? 'light' : 'dark')
  window.addEventListener('message', (event: MessageEvent) => {
    if (event.origin !== window.location.origin) return
    const data = event.data as LfdMessage | null
    if (data?.type === 'lfd-theme' && (data.theme === 'light' || data.theme === 'dark')) {
      apply(data.theme)
    }
    if (data?.type === 'lfd-view') view(data)
  })
  if (framed) reportHeight()
  return true
}

/**
 * Behind the gateway an expired login answers API calls with a redirect to Google. Fetch is
 * told not to follow it; reloading the site page around the app then signs in again.
 */
export function gatewayFetch(input: string, init: RequestInit = {}): Promise<Response> {
  if (!GATEWAY) return fetch(input, init)
  return fetch(input, { ...init, redirect: 'manual' }).then((res) => {
    if (res.type === 'opaqueredirect') {
      ;(window.top ?? window).location.reload()
      throw new Error('Signed out')
    }
    return res
  })
}

/**
 * Tell the site's page which page (tab) is open, so it keeps it in its address
 * (/admin/<app>/#<page>) and a reload opens it again (website AdminView.astro).
 */
export function tellPage(page: string): void {
  if (window.parent === window) return
  window.parent.postMessage({ type: 'lfd-page', page }, window.location.origin)
}
