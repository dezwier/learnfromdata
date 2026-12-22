import type { PromptStatus } from '../lib/contracts/adminCardsContract'

export function PromptFilter({ value, onChange }: { value: PromptStatus; onChange: (v: PromptStatus) => void }) {
  return (
    <>
      <label className="learn-filter-field">
        <span>Prompt</span>
        <select className="learn-filter-input" value={value} onChange={(e) => onChange(e.target.value as PromptStatus)}>
          <option value="">All</option>
          <option value="current">Up to date</option>
          <option value="outdated">Outdated</option>
          <option value="untracked">Untracked</option>
        </select>
      </label>
    </>
  )
}
