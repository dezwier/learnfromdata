import type { ComponentType } from 'react'
import { UsersPage } from './shared/UsersPage'
import { OpsPage } from './shared/OpsPage'
import { AnalyticsTab } from './apps/talivo/analytics/AnalyticsTab'
import { LearnTab } from './apps/talivo/learn/LearnTab'
import { GuidesTab } from './apps/talivo/guides/GuidesTab'
import { ReportTab } from './apps/talivo/report/ReportTab'
import { ConfigTab } from './apps/talivo/config/ConfigTab'

/**
 * Every app in the admin. The shared pages (Users, Ops) call the app's lfd-admin router at
 * `adminApi`; an app's own pages call its API however they like. nginx forwards
 * /admin/<slug>/(api|assets)/ to that app's API with its keys (website/nginx.conf).
 */
export type Page = { id: string; label: string; component: ComponentType }

export type AdminApp = {
  slug: string
  name: string
  /** The app's lfd-admin router, under /admin/<slug>/. */
  adminApi: string
  pages: Page[]
}

export const SHARED_PAGES: Page[] = [
  { id: 'users', label: 'Users', component: UsersPage },
  { id: 'ops', label: 'Ops', component: OpsPage },
]

export const APPS: AdminApp[] = [
  {
    slug: 'talivo',
    name: 'Talivo',
    adminApi: '/api/v1/admin/lfd',
    pages: [
      { id: 'cards', label: 'Cards', component: AnalyticsTab },
      { id: 'learn', label: 'Learn', component: LearnTab },
      { id: 'guides', label: 'Guides', component: GuidesTab },
      { id: 'report', label: 'Report', component: ReportTab },
      { id: 'config', label: 'Config', component: ConfigTab },
    ],
  },
  // Only the shared pages for now (Users, Ops, with their scheduled-job settings).
  { slug: 'mesozoica', name: 'Mesozoica', adminApi: '/api/v1/admin/lfd', pages: [] },
  { slug: 'encyclopia', name: 'Encyclopia', adminApi: '/api/v1/admin/lfd', pages: [] },
  { slug: 'cycletravels', name: 'Cycle Travels', adminApi: '/api/v1/admin/lfd', pages: [] },
]

export function appFor(slug: string): AdminApp | undefined {
  return APPS.find((a) => a.slug === slug)
}

export function pagesFor(app: AdminApp): Page[] {
  return [...SHARED_PAGES, ...app.pages]
}
