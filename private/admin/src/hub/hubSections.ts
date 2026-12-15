import { HostingCostsView } from '../shared/platform/HostingCostsView'
import { AiCostsView } from '../shared/platform/AiCostsView'
import { ResourcesView } from '../shared/platform/ResourcesView'
import { StatusView } from '../shared/platform/StatusView'
import { StorageCostsView } from '../shared/platform/StorageCostsView'
import { SECTION_LABELS, type Section } from '../sections'
import studio from '../studio-apps.json'

/**
 * The public hub (learnfromdata.ai/hub/<app>/): of the admin's tabs, only what anyone may see,
 * Monitoring (Status, Resources) and Costs, read from the platform service's public answers. The
 * same views as in the admin; this build holds nothing else of it (vite.hub.config.ts).
 */
export const HUB_SECTIONS: Section[] = [
  {
    id: 'monitoring',
    label: SECTION_LABELS.monitoring,
    views: [
      { id: 'status', label: 'Status', component: StatusView },
      { id: 'resources', label: 'Resources', component: ResourcesView, ownSidebar: true },
    ],
  },
  {
    id: 'costs',
    label: SECTION_LABELS.costs,
    views: [
      { id: 'hosting', label: 'Hosting', component: HostingCostsView },
      { id: 'storage', label: 'Storage', component: StorageCostsView },
      { id: 'ai', label: 'AI models', component: AiCostsView },
    ],
  },
]

/** Every app of the studio (the repo's apps.json), and "all": every app at once. */
export function hubName(slug: string): string | undefined {
  if (slug === 'all') return 'All apps'
  return studio.apps.find((a) => a.slug === slug)?.name
}
