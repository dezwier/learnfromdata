import { useQuery } from '@tanstack/react-query'
import { listRuns, type Run } from '../lib/contracts/adminCardsContract'

/** The admin's prefill runs, shared by every generate button on the Cards tab. */

const ACTIVE = new Set(['pending', 'running'])
export const RUNS_KEY = ['admin', 'cron-runs'] as const

export function isActive(run: Run | undefined): boolean {
  return run != null && ACTIVE.has(run.status)
}

/** Every generate button reads the same run list; it polls while any run is active. */
export function useRuns() {
  return useQuery({
    queryKey: RUNS_KEY,
    queryFn: () => listRuns(20),
    refetchInterval: (query) => ((query.state.data?.items ?? []).some((r) => isActive(r)) ? 1500 : false),
    refetchOnWindowFocus: true,
  })
}

/** Max and rerun of a level's generate button; its row buttons use the same. */
export type GenerateSettings = { maxItems: number; rerun: boolean }
export const DEFAULT_SETTINGS: GenerateSettings = { maxItems: 200, rerun: false }
