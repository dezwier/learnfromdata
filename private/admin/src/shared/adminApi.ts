import { appFor } from '../apps'
import { CURRENT } from '../lib/route'

/** Path of the current app's lfd-admin endpoint, e.g. adminPath('users') → /api/v1/admin/lfd/users. */
export function adminPath(path: string): string {
  return `${appFor(CURRENT.slug)?.adminApi ?? ''}/${path}`
}
