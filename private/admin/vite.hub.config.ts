import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The public hub (src/hub/: Monitoring and Costs, learnfromdata.ai/hub/<app>/), built on its own
// so the public gets none of the admin: nginx serves dist-hub at /hub/_app/ (files) and
// /hub/<app>/app/<view> (hub.html). The admin's build is vite.config.ts.
export default defineConfig({
  base: '/hub/_app/',
  plugins: [react()],
  build: {
    outDir: 'dist-hub',
    rollupOptions: { input: 'hub.html' },
  },
})
