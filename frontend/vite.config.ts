import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/* The build lands inside the Python package, because the image ships one tree.
   Manifest mode lets the /app shell template find the hashed file names. */
export default defineConfig({
  plugins: [react()],
  base: "/static/app/",
  build: {
    outDir: "../static/app",
    emptyOutDir: true,
    manifest: true,
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ["react", "react-dom", "react-router-dom"],
          flow: ["@xyflow/react"],
          // Reached only through a dynamic import, so this stays out of the entry bundle.
          jax: ["@jax-js/jax"],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:7091",
    },
  },
});
