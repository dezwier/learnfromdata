import { CURRENT } from './route'

/**
 * Every API call goes to the same origin, under /admin/<app>/: the site's nginx forwards
 * /admin/<app>/api/ and /admin/<app>/assets/ to that app's API and adds its keys after the
 * site's login (website/nginx.conf). In `npm run dev` the Vite proxy does the same (vite.config.ts).
 */
export function apiUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`
  return `/admin/${CURRENT.slug}${p}`
}

/** Files stored by the app's API (`/assets/...`), or a full URL as it is. */
export function assetUrl(path: string): string {
  const trimmed = path.trim()
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return apiUrl(trimmed)
}

/** Talivo's teaching-language flags, shipped with the admin (public/talivo/language-flags/). */
export function languageFlagUrl(code: string): string {
  return `${import.meta.env.BASE_URL}talivo/language-flags/${code.trim().toLowerCase()}.png`
}
