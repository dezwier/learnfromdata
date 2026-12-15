import { RANGES, type RangeId } from './platformData'

/** 24 hours, 7 days or 30 days: one range for all the platform's views. */
export function RangeSwitch({ range, onChange }: { range: RangeId; onChange: (r: RangeId) => void }) {
  return (
    <div className="lfd-seg" role="group" aria-label="Range">
      {RANGES.map((r) => (
        <button
          key={r.id}
          type="button"
          className={r.id === range ? 'active' : undefined}
          aria-pressed={r.id === range}
          onClick={() => onChange(r.id)}
        >
          {r.label}
        </button>
      ))}
    </div>
  )
}
