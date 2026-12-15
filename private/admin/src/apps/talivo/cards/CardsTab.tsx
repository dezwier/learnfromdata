import { useEffect, useState } from 'react'
import type { ViewProps } from '../../../sections'
import { useQuery } from '@tanstack/react-query'
import { FilterSidebar } from '../../../components/FilterSidebar'
import {
  getCardsDimensions,
  type CardsDimensions,
  type CardsFilters,
  type CardsLevel,
} from '../lib/contracts/adminCardsContract'
import { CardsLevelView } from './CardsLevel'
import { CardsSidebar } from './CardsSidebar'
import { defaultFilters, EMPTY_FILTERS } from './filters'
import { ConceptsLevel } from './ConceptsLevel'
import { LemmasLevel } from './LemmasLevel'
import './cards.css'

/**
 * Talivo's Cards tab: three levels under one set of filters (left).
 * Concepts (one per meaning: its image), lemmas (one per concept and language: its text),
 * cards (one per lemma and explanation language: its lemma breakdown). Each level has its
 * charts, a generate button running the nightly prefill on what the filters leave to make, and
 * its table. The filters start on A1.1.
 */

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), ms)
    return () => window.clearTimeout(timer)
  }, [value, ms])
  return debounced
}

export function CardsTab({ nav }: ViewProps) {
  const [level, setLevel] = useState<CardsLevel>('concepts')
  const [filters, setFilters] = useState<CardsFilters | null>(null)
  const dims = useQuery({ queryKey: ['admin', 'cards', 'dimensions'], queryFn: getCardsDimensions, staleTime: 5 * 60_000 })

  // Start on A1.1 once the topics are known (set while rendering, not in an effect).
  if (filters === null && dims.data) setFilters(defaultFilters(dims.data))
  if (filters === null && dims.isError) setFilters(EMPTY_FILTERS)

  const shown = filters ?? EMPTY_FILTERS
  const applied = useDebounced(shown, 300)
  // Queries wait for the default filters and for typing to settle (the view keeps its last data).
  const ready = filters !== null && JSON.stringify(applied) === JSON.stringify(shown)

  const props = { filters: applied, onFilters: setFilters, dims: dims.data, ready }
  return (
    <div className="analytics learn-layout cards-tab">
      <FilterSidebar nav={nav}>
        <CardsSidebar
          level={level}
          onLevel={setLevel}
          filters={shown}
          onFilters={setFilters}
          dims={dims.data}
          dimsLoading={dims.isPending}
        />
      </FilterSidebar>
      <div className="learn-charts-main">
        {dims.isError && <p className="error">Could not load the filters: {String(dims.error)}</p>}
        {level === 'concepts' && <ConceptsLevel {...props} />}
        {level === 'lemmas' && <LemmasLevel {...props} />}
        {level === 'cards' && <CardsLevelView {...props} />}
      </div>
    </div>
  )
}

export type LevelProps = {
  filters: CardsFilters
  onFilters: (next: CardsFilters) => void
  dims: CardsDimensions | undefined
  /** False until the default filters are set: no queries before then. */
  ready: boolean
}
