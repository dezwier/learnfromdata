import type { ComponentType, ReactNode } from 'react'
import { UsersPage } from './shared/UsersPage'
import { OpsPage } from './shared/OpsPage'
import { ConfigPage } from './shared/ConfigPage'
import { AnalyticsPage } from './shared/AnalyticsPage'
import type { ConfigEditor } from './shared/configData'
import { CardsTab } from './apps/talivo/cards/CardsTab'
import { LearnTab } from './apps/talivo/learn/LearnTab'
import { GuidesTab } from './apps/talivo/guides/GuidesTab'
import { ReportTab } from './apps/talivo/report/ReportTab'
import { ShopTab } from './apps/talivo/shop/ShopTab'
import { talivoConfigEditors } from './apps/talivo/config/editors'
import studio from './studio-apps.json'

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
  /** The app's own view on the Analytics page, next to Users in its sidebar's switch. The
   * component lays out its own sidebar (FilterSidebar) and puts `switcher` at its top. */
  analyticsSection?: { title: string; component: ComponentType<{ switcher?: ReactNode }> }
  /** Old page ids that now open another page (a bookmark of a page that moved). */
  pageAliases?: Record<string, string>
}

export const SHARED_PAGES: Page[] = [
  { id: 'users', label: 'Users', component: UsersPage },
  { id: 'ops', label: 'Ops', component: OpsPage },
  { id: 'config', label: 'Config', component: ConfigPage },
  { id: 'analytics', label: 'Analytics', component: AnalyticsPage },
]

/** The app's own pages and editors, after the shared ones; an app without an entry has only the shared pages. */
const OWN: Record<string, Partial<Pick<AdminApp, 'pages' | 'configEditors' | 'analyticsSection' | 'pageAliases'>>> = {
  talivo: {
    pages: [
      { id: 'cards', label: 'Cards', component: CardsTab },
      { id: 'guides', label: 'Guides', component: GuidesTab },
      { id: 'report', label: 'Report', component: ReportTab },
      { id: 'shop', label: 'Shop', component: ShopTab },
    ],
    configEditors: talivoConfigEditors,
    analyticsSection: { title: 'Learning', component: LearnTab },
    pageAliases: { learn: 'analytics' },
  },
}

/** The apps with an admin, from the repo's apps.json (copied here as studio-apps.json by scripts/sync_apps.py). */
export const APPS: AdminApp[] = studio.apps
  .filter((a) => a.admin)
  .map((a) => ({
    slug: a.slug,
    name: a.name,
    adminApi: '/api/v1/admin/lfd',
    pages: OWN[a.slug]?.pages ?? [],
    configEditors: OWN[a.slug]?.configEditors,
    analyticsSection: OWN[a.slug]?.analyticsSection,
    pageAliases: OWN[a.slug]?.pageAliases,
  }))

export function appFor(slug: string): AdminApp | undefined {
  return APPS.find((a) => a.slug === slug)
}

export function pagesFor(app: AdminApp): Page[] {
  return [...SHARED_PAGES, ...app.pages]
}
