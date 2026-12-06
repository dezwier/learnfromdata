/**
 * Where we are: private.learnfromdata.ai/admin/<app>/app/<page>. The site's page around the
 * admin (top bar, app switcher) loads that address in its iframe.
 */
export type Route = { slug: string; page: string }

const PATTERN = /^\/admin\/([a-z0-9-]+)\/app(?:\/([a-z0-9-]*))?/

export function routeFromPathname(pathname: string): Route {
  const m = PATTERN.exec(pathname)
  if (!m || m[1] === '_app') return { slug: '', page: '' }
  return { slug: m[1], page: m[2] ?? '' }
}

export function pathFor(slug: string, page: string): string {
  return `/admin/${slug}/app/${page}`
}

/** The app this admin is showing, read once: it never changes without a page load. */
export const CURRENT = routeFromPathname(window.location.pathname)
