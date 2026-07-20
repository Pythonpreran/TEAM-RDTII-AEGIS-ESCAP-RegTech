/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vite + Vitest configuration for the RDTII-AEGIS Audit UI.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    // Proxy the versioned REST API to the demo backend (demo_server.py) so the
    // Audit UI's /api/v1 calls reach FastAPI on :8000 during `npm run dev`.
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.{test,spec}.{ts,tsx}"],
  },
});
