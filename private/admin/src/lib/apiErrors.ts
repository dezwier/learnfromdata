/**
 * Turn FastAPI error JSON into a short user-facing string.
 * Railway production uses API key middleware: type InvalidOrMissingApiKey.
 */
export function messageFromApiError(
  json: unknown,
  status: number,
  fallback: string,
): string {
  const o = json as { detail?: unknown; type?: string }
  if (o?.type === 'InvalidOrMissingApiKey' || (status === 403 && o?.detail === 'Forbidden')) {
    return (
      'Invalid or missing API key. In admin-web/.env set API_CLIENT_KEY=<Railway API_CLIENT_SECRET>, ' +
      'then restart npm run dev.'
    )
  }
  if (typeof o?.detail === 'string') {
    if (o.detail === 'Admin only') {
      return 'The gateway user is not an admin (is_admin=false for ADMIN_GATEWAY_USER_EMAIL).'
    }
    if (status === 401) {
      return 'Not signed. In admin-web/.env set ADMIN_GATEWAY_KEY=<the API admin_gateway_key>, then restart npm run dev.'
    }
    if (status === 404 && (o.detail === 'Not Found' || o.detail === 'Not found')) {
      return (
        'Admin API not found (404). The server you are calling does not expose /api/v1/admin/… yet. ' +
        'Deploy the latest `api/` code to Railway (includes admin analytics & reports), then retry. ' +
        'Check GET /api/v1/admin/analytics/concepts-over-time in /docs on the same host.'
      )
    }
    return o.detail
  }
  if (Array.isArray(o?.detail)) {
    return JSON.stringify(o.detail)
  }
  return fallback
}
