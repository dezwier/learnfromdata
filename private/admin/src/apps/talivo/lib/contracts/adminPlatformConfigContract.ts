import { apiFetch } from '../../../../lib/api'

export type PlatformConfigValueType = 'int' | 'float' | 'str' | 'json'
export type PlatformConfigGroup =
  | 'quotas'
  | 'notifications'
  | 'exercise'
  | 'srs'
  | 'languages'
  | 'crons'
  | 'app'
  | 'progress'

export type PlatformConfigItem = {
  key: string
  label: string
  description: string
  type: PlatformConfigValueType
  group: PlatformConfigGroup
  default: unknown
  effective: unknown
  source: 'default' | 'override'
  min_value: number | null
  max_value: number | null
  updated_at: string | null
  updated_by_username: string | null
}

export type PlatformConfigListResponse = {
  items: PlatformConfigItem[]
}

export async function fetchPlatformConfig(): Promise<PlatformConfigListResponse> {
  return apiFetch<PlatformConfigListResponse>('/api/v1/admin/platform-config')
}

export async function patchPlatformConfig(
  updates: Record<string, unknown>,
): Promise<PlatformConfigListResponse> {
  return apiFetch<PlatformConfigListResponse>('/api/v1/admin/platform-config', {
    method: 'PATCH',
    body: JSON.stringify({ updates }),
  })
}
