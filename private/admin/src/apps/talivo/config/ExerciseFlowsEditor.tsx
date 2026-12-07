import { useState } from 'react'
import type { ConfigEditorProps } from '../../../shared/configData'

const FLOWS = ['new', 'learned', 'practice_swipe', 'drawer_single'] as const

/** The exercise steps per flow (`exercise_flows`), one JSON list each. */
export function ExerciseFlowsEditor({ value, onChange }: ConfigEditorProps) {
  const flows = (value && typeof value === 'object' ? value : {}) as Record<string, unknown>
  const [texts, setTexts] = useState<Record<string, string>>({})
  const [invalid, setInvalid] = useState<string[]>([])

  function edit(flow: string, text: string) {
    const nextTexts = { ...texts, [flow]: text }
    setTexts(nextTexts)
    const next: Record<string, unknown> = { ...flows }
    const bad: string[] = []
    for (const [name, raw] of Object.entries(nextTexts)) {
      try {
        next[name] = JSON.parse(raw)
      } catch {
        bad.push(name)
      }
    }
    setInvalid(bad)
    if (bad.length === 0) onChange(next)
  }

  return (
    <>
      {invalid.length > 0 && (
        <p className="error">Not valid JSON, not saved: {invalid.join(', ')}</p>
      )}
      <div className="config-flow-grid">
        {FLOWS.map((flow) => (
          <div key={flow} className="config-flow-block">
            <label className="config-flow-label" htmlFor={`cfg-flow-${flow}`}>
              <code>{flow}</code>
            </label>
            <textarea
              id={`cfg-flow-${flow}`}
              className="config-input config-input--code"
              rows={20}
              value={texts[flow] ?? JSON.stringify(flows[flow] ?? [], null, 2)}
              onChange={(e) => edit(flow, e.target.value)}
              spellCheck={false}
            />
          </div>
        ))}
      </div>
    </>
  )
}
