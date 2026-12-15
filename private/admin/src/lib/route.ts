/**
 * Where we are: private.learnfromdata.ai/admin/<app>/app/<view> (the admin), or
 * learnfromdata.ai/hub/<app>/app/<view> (the public hub, src/hub/). The site's page around it
 * (top bar, app switcher) loads that address in its iframe.
 */
export type Route = { prefix: 'admin' | 'hub'; slug: string; page: string }

const PATTERN = /^\/(admin|hub)\/([a-z0-9-]+)\/app(?:\/([a-z0-9-]*))?/

export function routeFromPathname(pathname: string): Route {
  const m = PATTERN.exec(pathname)
  if (!m || m[2] === '_app') return { prefix: 'admin', slug: '', page: '' }
  return { prefix: m[1] as Route['prefix'], slug: m[2], page: m[3] ?? '' }
}

export function pathFor(slug: string, page: string, prefix: Route['prefix'] = 'admin'): string {
  return `/${prefix}/${slug}/app/${page}`
}

/** The app this admin is showing, read once: it never changes without a page load. */
export const CURRENT = routeFromPathname(window.location.pathname)
