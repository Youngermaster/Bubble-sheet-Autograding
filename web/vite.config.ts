import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API runs separately (`uv run omr serve`). Proxying keeps the browser on a
// single origin in development, so no CORS round trips and no absolute URLs in
// the client code.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.OMR_API_URL ?? "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
