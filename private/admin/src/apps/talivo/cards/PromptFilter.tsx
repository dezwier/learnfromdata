import type { PromptStatus } from '../lib/contracts/adminCardsContract'

export function PromptFilter({ value, onChange }: { value: PromptStatus; onChange: (v: PromptStatus) => void }) {
  return (
    <>
      <label className="learn-filter-field">
        <span>Prompt version</span>
        <select className="learn-filter-input" value={value} onChange={(e) => onChange(e.target.value as PromptStatus)}>
          <option value="">All</option>
          <option value="current">Up to date</option>
          <option value="outdated">Outdated</option>
          <option value="untracked">Untracked</option>
        </select>
      </label>
      {!value && (
        <p className="muted cards-level-note">
          Generate also makes again the selected model&apos;s work whose prompt is outdated or untracked, and lemmas typed by hand.
        </p>
      )}
      {value && (
        <p className="muted cards-level-note">
          {value === 'current' ? 'Made with today\'s instructions.' : value === 'outdated' ? 'Instructions changed since generation.' : 'No prompt version was recorded.'}
          {' '}Generate refreshes matching work, even with the same model.
        </p>
      )}
    </>
  )
}
