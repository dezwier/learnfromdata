import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClientProvider } from '@tanstack/react-query'
import '../index.css'
import '../themes.css'
import '../lib/chartSetup'
import { applyTheme, bootstrapTheme } from '../lib/theme'
import { bootstrapEmbed } from '../lib/gateway'
import { queryClient } from '../lib/queryClient'
import { HubApp } from './HubApp'

// In the site's page the site decides the theme; on its own, the saved preference.
if (!bootstrapEmbed(applyTheme)) {
  bootstrapTheme()
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <HubApp />
    </QueryClientProvider>
  </StrictMode>,
)
