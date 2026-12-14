import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Dev requests to /api and /health go through this proxy, so the browser
// talks to its own origin and the API's CORS policy is not involved.
// VITE_API_BASE (read by src/api/client.ts) bypasses the proxy instead.
const proxyTarget = process.env.VITE_PROXY_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Must stay http://localhost:5173: the API's default CORS origin.
    host: "localhost",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: proxyTarget, changeOrigin: true },
      "/health": { target: proxyTarget, changeOrigin: true },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    restoreMocks: true,
    unstubGlobals: true,
    // Also run the *.test-d.ts type tests (src/api/client.test-d.ts).
    typecheck: { enabled: true, tsconfig: "./tsconfig.app.json" },
  },
});
