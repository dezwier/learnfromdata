import type { ComponentType, ReactNode } from 'react'

/**
 * The admin's four tabs, the same for every app, by what you come to do:
 * - Analytics: how the app is used (read only).
 * - Monitoring: is everything running smoothly.
 * - Config: decisions (settings, crons, users, the app's content and shop).
 * - Costs: what the app costs.
 * Each tab is a list of views in its sidebar: the shared ones first, then the app's own.
 */
export type SectionId = 'analytics' | 'monitoring' | 'config' | 'costs'

/** `nav` is the tab's list of views; a view with its own sidebar puts it at the top of it. */
export type ViewProps = { nav?: ReactNode }

export type View = {
  /** Unique over all tabs: it is the address (/admin/<app>/app/<id>). */
  id: string
  label: string
  component: ComponentType<ViewProps>
  /** The view lays out its own FilterSidebar and puts `nav` in it; else the shell adds one. */
  ownSidebar?: boolean
}

export type Section = { id: SectionId; label: string; views: View[] }

export const SECTION_LABELS: Record<SectionId, string> = {
  analytics: 'Analytics',
  monitoring: 'Monitoring',
  config: 'Config',
  costs: 'Costs',
}

export const SECTION_ORDER: SectionId[] = ['analytics', 'monitoring', 'config', 'costs']

/** Addresses of pages that moved, for bookmarks and reloads of the old tabs. */
export const VIEW_ALIASES: Record<string, string> = {
  ops: 'jobs',
  report: 'reports',
  learn: 'learning',
}
