import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { apiFetch } from '../lib/api'
import { ScheduledJobs } from './ScheduledJobs'

vi.mock('../lib/api', () => ({ apiFetch: vi.fn().mockResolvedValue({}) }))
vi.mock('./adminApi', () => ({ adminPath: (path: string) => path }))

it('saves one model alongside a list filter without changing the schedule', async () => {
  const client = new QueryClient()
  const host = document.createElement('div')
  const root = createRoot(host)
  const entry = { schedule: '0 2 * * *', enabled: true, params: { generation_model: null, languages: ['lt'] } }
  const job = {
    ...entry, id: 'vocab_breakdown', default: entry, last_run: null, runs: [],
    options: {
      generation_model: [{ value: '', label: 'Default (gpt-6.1-terra)' }, { value: 'gpt-6-luna', label: 'Luna' }],
      languages: [{ value: 'lt', label: 'Lithuanian' }],
    },
  }
  vi.stubGlobal('React', React)
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  try {
    await act(async () => root.render(
      <QueryClientProvider client={client}><ScheduledJobs jobs={[job]} editable /></QueryClientProvider>,
    ))
    await act(async () => host.querySelector<HTMLButtonElement>('.lfd-cron-main')!.click())
    const select = host.querySelector('select')!
    expect(select.multiple).toBe(false)
    await act(async () => {
      select.value = 'gpt-6-luna'
      select.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await act(async () => {
      host.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
    })
    const [url, options] = vi.mocked(apiFetch).mock.calls[0]
    expect(url).toBe('ops/scheduled/vocab_breakdown')
    expect(JSON.parse(String(options?.body))).toEqual({
      ...entry, params: { languages: ['lt'], generation_model: 'gpt-6-luna' },
    })
  } finally {
    await act(async () => root.unmount())
    client.clear()
    vi.unstubAllGlobals()
  }
})
