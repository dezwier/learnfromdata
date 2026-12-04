import { defineConfig } from "astro/config";
import tailwind from "@astrojs/tailwind";

export default defineConfig({
  site: "https://learnfromdata.ai",
  integrations: [tailwind({ applyBaseStyles: false })],
  // `npm run dev` only: what nginx does in production for the Tree of Dinosaurs (no caching, no resizing).
  vite: {
    server: {
      proxy: {
        "/dino-tree/api/dinosaurs": {
          target: "https://mesozoica-production.up.railway.app",
          changeOrigin: true,
          rewrite: (p) => p.replace(/^\/dino-tree\/api\/dinosaurs\?offset=(\d+).*$/, "/api/v1/dinosaurs?mode=catalog&sort=name&limit=500&offset=$1"),
        },
        "/dino-tree/img": {
          target: "https://mesozoica-production.up.railway.app",
          changeOrigin: true,
          rewrite: (p) => p.replace(/^\/dino-tree\/img\/\d+\//, "/media/dinosaurs/"),
        },
      },
    },
  },
});
