import { useState } from 'react'
import { languageFlagUrl } from '../../../lib/config'

type Props = {
  code: string
  className?: string
}

export function LanguageFlagImage({ code, className }: Props) {
  const [failed, setFailed] = useState(false)
  const normalized = code.trim().toLowerCase()

  if (failed) {
    return (
      <span className={`language-flag-fallback${className ? ` ${className}` : ''}`}>
        {normalized.toUpperCase()}
      </span>
    )
  }

  return (
    <img
      className={className}
      src={languageFlagUrl(normalized)}
      alt=""
      decoding="async"
      draggable={false}
      onError={() => setFailed(true)}
    />
  )
}
