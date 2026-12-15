/**
 * The tabs' icons: 24×24 outline drawings in the text colour (currentColor), by page id. A page
 * without one gets the dot.
 */
const PATHS: Record<string, string[]> = {
  // People: two heads and shoulders.
  users: ['M16 20v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 18.5V20', 'M10 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z', 'M20 20v-1.5a3.5 3.5 0 0 0-2.5-3.35', 'M15.5 4.15a3.5 3.5 0 0 1 0 6.7'],
  // Jobs and runs: a pulse line.
  ops: ['M3 12h4l3-8 4 16 3-8h4'],
  // Settings: three sliders.
  config: ['M4 6h10', 'M18 6h2', 'M16 4v4', 'M4 12h4', 'M12 12h8', 'M10 10v4', 'M4 18h12', 'M20 18h0', 'M18 16v4'],
  // Figures over time: a rising line over an axis.
  analytics: ['M4 4v16h16', 'M7 15l4-4 3 3 5-6'],
  // Flashcards: a stack.
  cards: ['M7 3h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z', 'M9 21h8a4 4 0 0 0 4-4V9'],
  // Lessons: an open book.
  guides: ['M12 7v13', 'M12 7a4 4 0 0 0-4-3H3v14h5a4 4 0 0 1 4 2', 'M12 7a4 4 0 0 1 4-3h5v14h-5a4 4 0 0 0-4 2'],
  // Reports from users: a flag.
  report: ['M5 21V4', 'M5 4h11l-2 4 2 4H5'],
  // The card shop: a bag.
  shop: ['M6 7h12l1 13H5L6 7z', 'M9 10V6a3 3 0 0 1 6 0v4'],
}

export function TabIcon({ id }: { id: string }) {
  const paths = PATHS[id]
  return (
    <svg className="tab-icon" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" focusable="false">
      {paths ? (
        paths.map((d) => <path key={d} d={d} />)
      ) : (
        <circle cx="12" cy="12" r="3.5" />
      )}
    </svg>
  )
}
