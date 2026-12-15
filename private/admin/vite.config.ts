import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import type { Plugin } from 'vite'

// In dev the public hub (src/hub/, built by vite.hub.config.ts) is at /hub/<app>/app/<view> too.
const hubPages: Plugin = {
  name: 'lfd-hub-pages',
  configureServer(server) {
    server.middlewares.use((req, _res, next) => {
      if (req.url && /^\/hub\/[a-z0-9-]+\/app(\/[a-z0-9-]*)?(\?.*)?$/.test(req.url)) req.url = '/hub.html'
      next()
    })
  },
}

// The build is served by the website's nginx at /admin/_app/ (assets) and /admin/<app>/app/
// (the page). In dev, open http://localhost:5173/admin/<app>/app/: this proxy forwards
// /admin/<app>/(api|assets)/ to that app's API and signs them, as nginx does in production,
// with ADMIN_DEV_<APP>_URL, _CLIENT_KEY and _GATEWAY_KEY from .env (never in the bundle).
export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxy: Record<string, object> = {}
  for (const [name, url] of Object.entries(env)) {
    const m = /^ADMIN_DEV_([A-Z0-9_]+)_URL$/.exec(name)
    if (!m || !url.trim()) continue
    const slug = m[1].toLowerCase().replace(/_/g, '-')
    const headers: Record<string, string> = {}
    const client = env[`ADMIN_DEV_${m[1]}_CLIENT_KEY`]?.trim()
    const gateway = env[`ADMIN_DEV_${m[1]}_GATEWAY_KEY`]?.trim()
    if (client) headers['X-API-Key'] = client
    if (gateway) headers['X-Admin-Gateway-Key'] = gateway
    proxy[`^/admin/${slug}/(api|assets)/`] = {
      target: url.trim(),
      changeOrigin: true,
      headers,
      rewrite: (p: string) => p.replace(new RegExp(`^/admin/${slug}`), ''),
    }
  }
  // The platform service's data (Monitoring, Costs): nginx serves it at /admin/_platform/ to
  // admins; in dev, the same answers from its public address.
  proxy['^/admin/_platform/'] = {
    target: env.ADMIN_DEV_PLATFORM_URL?.trim() || 'https://learnfromdata.ai',
    changeOrigin: true,
    rewrite: (p: string) => p.replace(/^\/admin\/_platform/, '/monitoring/app'),
  }
  return {
    base: command === 'build' ? '/admin/_app/' : '/',
    plugins: [react(), hubPages],
    server: { proxy },
  }
})
