import { modelStyle } from './modelColors'
import './modelSelect.css'

export function ModelBadge({ model }: { model: string }) {
  return <span className="lfd-model-badge" style={modelStyle(model)}>{model}</span>
}

export function ModelSelect({ value, options, onChange, disabled, label, fallback }: {
  value: string
  options: { value: string; label: string }[]
  onChange: (model: string) => void
  disabled?: boolean
  label: string
  fallback: string
}) {
  return (
    <label className="lfd-model-select">
      Model
      <select aria-label={label} value={value} disabled={disabled}
        style={modelStyle(value || fallback)} onChange={(e) => onChange(e.target.value)}>
        {options.map((option) => (
          <option key={option.value} value={option.value} style={modelStyle(option.value || fallback)}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  )
}
