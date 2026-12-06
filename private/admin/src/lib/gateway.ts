/**
 * The admin is served at private.learnfromdata.ai/admin/<app>/app/, behind the site's login
 * (Sign in with Google, admins only); its nginx adds each app's API credentials. So the admin
 * has no login screen and sends no token or key of its own. It sits in an iframe under the
 * site's top bar and follows the site's light/dark theme. `npm run dev` runs it on its own.
 */
export const GATEWAY = !import.meta.env.DEV

export type SiteTheme = 'light' | 'dark'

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
    const data = event.data as { type?: string; theme?: string } | null
    if (data?.type === 'lfd-theme' && (data.theme === 'light' || data.theme === 'dark')) {
      apply(data.theme)
    }
  })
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
