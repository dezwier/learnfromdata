import { useState, type ReactNode, type SyntheticEvent } from 'react'
import { useMediaQuery } from '../lib/useMediaQuery'

type Props = {
  children?: ReactNode
  summary?: string
  /** The tab's views (ViewNav), above the filters and always shown, also on a phone. */
  nav?: ReactNode
}

export function FilterSidebar({ children, summary = 'Filters', nav }: Props) {
  const isMobile = useMediaQuery('(max-width: 800px)')
  const [mobileOpen, setMobileOpen] = useState(false)
  // Collapse when the screen turns narrow (reset during render, not in an effect).
  const [wasMobile, setWasMobile] = useState(isMobile)
  if (wasMobile !== isMobile) {
    setWasMobile(isMobile)
    setMobileOpen(!isMobile)
  }

  const open = isMobile ? mobileOpen : true

  function onToggle(e: SyntheticEvent<HTMLDetailsElement>) {
    if (!isMobile) return
    setMobileOpen(e.currentTarget.open)
  }

  return (
    <aside className={children ? 'panel learn-filters-sidebar' : 'panel learn-filters-sidebar learn-filters-sidebar--nav'}>
      {nav}
      {children && (
        <details className="learn-filters-details" open={open} onToggle={onToggle}>
          <summary className="learn-filters-summary">{summary}</summary>
          <div className="learn-filters-body">
            <h2 className="learn-filters-heading">{summary}</h2>
            {children}
          </div>
        </details>
      )}
    </aside>
  )
}
