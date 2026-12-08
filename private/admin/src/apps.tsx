import type { ComponentType } from 'react'
import { UsersPage } from './shared/UsersPage'
import { OpsPage } from './shared/OpsPage'
import { ConfigPage } from './shared/ConfigPage'
import { AnalyticsPage } from './shared/AnalyticsPage'
import type { ConfigEditor } from './shared/configData'
import { AnalyticsTab } from './apps/talivo/analytics/AnalyticsTab'
import { LearnTab } from './apps/talivo/learn/LearnTab'
import { GuidesTab } from './apps/talivo/guides/GuidesTab'
import { ReportTab } from './apps/talivo/report/ReportTab'
import { talivoConfigEditors } from './apps/talivo/config/editors'

/**
 * Every app in the admin. The shared pages (Users, Ops, Config, Analytics) call the app's lfd-admin router at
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
  /** The app's own editors for some settings on the Config page, by key. */
  configEditors?: Record<string, ConfigEditor>
}

export const SHARED_PAGES: Page[] = [
  { id: 'users', label: 'Users', component: UsersPage },
  { id: 'ops', label: 'Ops', component: OpsPage },
  { id: 'config', label: 'Config', component: ConfigPage },
  { id: 'analytics', label: 'Analytics', component: AnalyticsPage },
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
    ],
    configEditors: talivoConfigEditors,
  },
  // Only the shared pages for now (Users, Ops, Config, Analytics).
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
