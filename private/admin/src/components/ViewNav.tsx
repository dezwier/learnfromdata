import { useLayoutEffect, useRef } from 'react'
import type { View } from '../sections'
import { TabIcon } from './TabIcon'

/** A tab's views, in its sidebar: a column on a wide screen, a row of chips on a phone. */
export function ViewNav({
  label,
  views,
  current,
  onPick,
}: {
  label: string
  views: View[]
  current: string
  onPick: (id: string) => void
}) {
  // On a phone the row scrolls: bring the open view into sight.
  const ref = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    const nav = ref.current
    const active = nav?.querySelector<HTMLElement>('.view-nav-btn.active')
    if (nav && active && nav.scrollWidth > nav.clientWidth) {
      const offset = active.getBoundingClientRect().left - nav.getBoundingClientRect().left
      nav.scrollLeft += offset - (nav.clientWidth - active.offsetWidth) / 2
    }
  }, [current])
  return (
    <nav ref={ref} className="view-nav" aria-label={label}>
      {views.map((v) => (
        <button
          key={v.id}
          type="button"
          className={v.id === current ? 'view-nav-btn active' : 'view-nav-btn'}
          aria-current={v.id === current ? 'page' : undefined}
          onClick={() => onPick(v.id)}
        >
          <TabIcon id={v.id} />
          <span>{v.label}</span>
        </button>
      ))}
    </nav>
  )
}
