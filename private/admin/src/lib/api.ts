import { apiUrl } from './config'
import { messageFromApiError } from './apiErrors'
import { gatewayFetch } from './gateway'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/** JSON call. The proxy in front (gateway nginx, or Vite in dev) signs every request. */
export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers)
  if (!headers.has('Content-Type') && init.body && typeof init.body === 'string') {
    headers.set('Content-Type', 'application/json')
  }
  const res = await gatewayFetch(apiUrl(path), { ...init, headers })
  const text = await res.text()
  let json: T = {} as T
  if (text) {
    try {
      json = JSON.parse(text) as T
    } catch {
      json = {} as T
    }
  }
  if (!res.ok) {
    const msg = messageFromApiError(json, res.status, res.statusText)
    throw new ApiError(res.status, msg)
  }
  return json
}

/** Binary GET (screenshots, exports). */
export async function apiFetchBlob(path: string): Promise<Blob> {
  const res = await gatewayFetch(apiUrl(path))
  if (!res.ok) {
    const text = await res.text()
    let json: unknown = {}
    try {
      json = text ? JSON.parse(text) : {}
    } catch {
      /* ignore */
    }
    const msg = messageFromApiError(json, res.status, res.statusText)
    throw new ApiError(res.status, msg)
  }
  return res.blob()
}

/** Multipart POST. Returns response body as Blob on success. */
export async function apiUploadFile(path: string, fieldName: string, file: File): Promise<Blob> {
  const form = new FormData()
  form.append(fieldName, file, file.name)
  const res = await gatewayFetch(apiUrl(path), { method: 'POST', body: form })
  if (!res.ok) {
    const text = await res.text()
    let json: unknown = {}
    try {
      json = text ? JSON.parse(text) : {}
    } catch {
      /* ignore */
    }
    const msg = messageFromApiError(json, res.status, res.statusText)
    throw new ApiError(res.status, msg)
  }
  return res.blob()
}
