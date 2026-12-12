import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API and the /live socket share an origin with the app in production (the
// server serves frontend/dist). In dev, Vite forwards both to the API so the
// browser still sees one origin and needs no CORS grant.
const api = process.env.ICONTEXT_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/live": { target: api, ws: true, changeOrigin: true },
      "/health": { target: api, changeOrigin: true },
      "/api": { target: api, changeOrigin: true },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/live": { target: api, ws: true, changeOrigin: true },
      "/health": { target: api, changeOrigin: true },
      "/api": { target: api, changeOrigin: true },
    },
  },
});
