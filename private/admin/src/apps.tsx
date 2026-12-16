import { UsersPage } from './shared/UsersPage'
import { CronsPage, OpsPage } from './shared/OpsPage'
import { ConfigPage } from './shared/ConfigPage'
import { AnalyticsPage } from './shared/AnalyticsPage'
import type { ConfigEditor } from './shared/configData'
import { ResourcesView } from './shared/platform/ResourcesView'
import { StatusView } from './shared/platform/StatusView'
import { HostingCostsView } from './shared/platform/HostingCostsView'
import { StorageCostsView } from './shared/platform/StorageCostsView'
import { AiCostsView } from './shared/platform/AiCostsView'
import { CardsTab } from './apps/talivo/cards/CardsTab'
import { LearnTab } from './apps/talivo/learn/LearnTab'
import { CourseTab } from './apps/talivo/course/CourseTab'
import { GuidesReading } from './apps/talivo/guides/GuidesReading'
import { GuidesTab } from './apps/talivo/guides/GuidesTab'
import { ReportTab } from './apps/talivo/report/ReportTab'
import { ShopTab } from './apps/talivo/shop/ShopTab'
import { talivoConfigEditors } from './apps/talivo/config/editors'
import { SECTION_LABELS, SECTION_ORDER, type Section, type SectionId, type View } from './sections'
import studio from './studio-apps.json'

/**
 * Every app in the admin. The shared views call the app's lfd-admin router at `adminApi`; an
 * app's own views call its API however they like. nginx forwards /admin/<slug>/(api|assets)/ to
 * that app's API with its keys (website/nginx.conf).
 */
export type AdminApp = {
  slug: string
  name: string
  /** The app's lfd-admin router, under /admin/<slug>/. */
  adminApi: string
  /** The app's own views, per tab, after the shared ones. */
  views: Partial<Record<SectionId, View[]>>
  /** The app's own editors for some settings on Config → Settings, by key. */
  configEditors?: Record<string, ConfigEditor>
}

/** The views every app has, per tab. */
export const SHARED_VIEWS: Record<SectionId, View[]> = {
  analytics: [{ id: 'activity', label: 'Users', component: AnalyticsPage }],
  monitoring: [
    { id: 'status', label: 'Status', component: StatusView },
    { id: 'resources', label: 'Resources', component: ResourcesView, ownSidebar: true },
    { id: 'jobs', label: 'Jobs', component: OpsPage },
  ],
  config: [
    { id: 'settings', label: 'Settings', component: ConfigPage },
    { id: 'crons', label: 'Crons', component: CronsPage },
    { id: 'users', label: 'Users', component: UsersPage },
  ],
  costs: [
    { id: 'hosting', label: 'Hosting', component: HostingCostsView },
    { id: 'storage', label: 'Storage', component: StorageCostsView },
    { id: 'ai', label: 'AI models', component: AiCostsView },
  ],
}

/** The app's own views and editors; an app without an entry has only the shared views. */
const OWN: Record<string, Partial<Pick<AdminApp, 'views' | 'configEditors'>>> = {
  talivo: {
    views: {
      analytics: [
        { id: 'learning', label: 'Learning', component: LearnTab, ownSidebar: true },
        { id: 'reading', label: 'Reading', component: GuidesReading, ownSidebar: true },
      ],
      config: [
        { id: 'cards', label: 'Cards', component: CardsTab, ownSidebar: true },
        { id: 'guides', label: 'Guides (old)', component: GuidesTab, ownSidebar: true },
        { id: 'course', label: 'Course', component: CourseTab, ownSidebar: true },
        { id: 'reports', label: 'Reports', component: ReportTab, ownSidebar: true },
        { id: 'shop', label: 'Shop', component: ShopTab },
      ],
    },
    configEditors: talivoConfigEditors,
  },
}

/** The apps with an admin, from the repo's apps.json (copied here as studio-apps.json by scripts/sync_apps.py). */
export const APPS: AdminApp[] = studio.apps
  .filter((a) => a.admin)
  .map((a) => ({
    slug: a.slug,
    name: a.name,
    adminApi: '/api/v1/admin/lfd',
    views: OWN[a.slug]?.views ?? {},
    configEditors: OWN[a.slug]?.configEditors,
  }))

export function appFor(slug: string): AdminApp | undefined {
  return APPS.find((a) => a.slug === slug)
}

/** The app's tabs, each with its views (shared first); a tab without views is left out. */
export function sectionsFor(app: AdminApp): Section[] {
  return SECTION_ORDER.map((id) => ({
    id,
    label: SECTION_LABELS[id],
    views: [...SHARED_VIEWS[id], ...(app.views[id] ?? [])],
  })).filter((s) => s.views.length > 0)
}
