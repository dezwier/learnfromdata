/**
 * The icons of the tabs and of their views: 24×24 outline drawings in the text colour
 * (currentColor), by tab or view id. One without a drawing gets the dot.
 */
const PEOPLE = ['M16 20v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 18.5V20', 'M10 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z', 'M20 20v-1.5a3.5 3.5 0 0 0-2.5-3.35', 'M15.5 4.15a3.5 3.5 0 0 1 0 6.7']
const PULSE = ['M3 12h4l3-8 4 16 3-8h4']
const PATHS: Record<string, string[]> = {
  // Tabs. Monitoring: a pulse line; Costs: a coin.
  monitoring: PULSE,
  costs: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z', 'M15 9.5a3.5 3.5 0 1 0 0 5', 'M7.5 11h5', 'M7.5 13.5h5'],
  // Views. Who uses the app; the job queue (stacked rows); the crons (a clock).
  activity: PEOPLE,
  jobs: ['M4 6h16', 'M4 12h16', 'M4 18h10'],
  crons: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z', 'M12 7v5l3 2'],
  settings: ['M4 6h10', 'M18 6h2', 'M16 4v4', 'M4 12h4', 'M12 12h8', 'M10 10v4', 'M4 18h12', 'M20 18h0', 'M18 16v4'],
  // Learning: a cap; Reading: an eye.
  learning: ['M2 9l10-5 10 5-10 5z', 'M6 11v5c3 2 9 2 12 0v-5', 'M22 9v6'],
  reading: ['M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z', 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z'],
  reports: ['M5 21V4', 'M5 4h11l-2 4 2 4H5'],
  // Railway's resources: a chip; Status: the pulse.
  resources: ['M7 7h10v10H7z', 'M10 3v4', 'M14 3v4', 'M10 17v4', 'M14 17v4', 'M3 10h4', 'M3 14h4', 'M17 10h4', 'M17 14h4'],
  status: PULSE,
  // Costs by kind: hosting (servers), storage (a drum), AI models (sparkles).
  hosting: ['M4 4h16v6H4z', 'M4 14h16v6H4z', 'M8 7h.01', 'M8 17h.01'],
  storage: ['M4 7c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3z', 'M4 7v10c0 1.7 3.6 3 8 3s8-1.3 8-3V7', 'M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3'],
  ai: ['M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z', 'M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z'],
  // People: two heads and shoulders.
  users: PEOPLE,
  // Jobs and runs: a pulse line.
  // Settings: three sliders.
  config: ['M4 6h10', 'M18 6h2', 'M16 4v4', 'M4 12h4', 'M12 12h8', 'M10 10v4', 'M4 18h12', 'M20 18h0', 'M18 16v4'],
  // Figures over time: a rising line over an axis.
  analytics: ['M4 4v16h16', 'M7 15l4-4 3 3 5-6'],
  // Flashcards: a stack.
  cards: ['M7 3h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z', 'M9 21h8a4 4 0 0 0 4-4V9'],
  // Lessons: an open book.
  course: ['M12 7v13', 'M12 7a4 4 0 0 0-4-3H3v14h5a4 4 0 0 1 4 2', 'M12 7a4 4 0 0 1 4-3h5v14h-5a4 4 0 0 0-4 2'],
  // Reports from users: a flag.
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
