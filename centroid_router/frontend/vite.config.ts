import path from "path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const backendTarget = process.env.VITE_BACKEND_URL || "http://127.0.0.1:8000";

const proxyConfig = {
  "/v1": {
    target: backendTarget,
    changeOrigin: true,
  },
  "/health": {
    target: backendTarget,
    changeOrigin: true,
  },
  "/api": {
    target: backendTarget,
    changeOrigin: true,
  },
  "/models": {
    target: backendTarget,
    changeOrigin: true,
  },
  "/route": {
    target: backendTarget,
    changeOrigin: true,
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    watch: {
      usePolling: process.platform === "win32",
    },
    proxy: proxyConfig,
  },
  preview: {
    port: 5173,
    proxy: proxyConfig,
  },
});
