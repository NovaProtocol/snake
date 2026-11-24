import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { existsSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";

/* ORT-Web's WASM loader resolves the binary through `new URL(..., import.meta.url)`,
   which Vite rewrites into an emitted asset. `copy:ort` already places one copy under
   `ort/`, which is where `ort.env.wasm.wasmPaths` points, so the emitted twin is removed
   after the bundle is written to keep exactly one 15 MB binary in the image. */
function dropDuplicateWasm() {
  return {
    name: "drop-duplicate-wasm",
    closeBundle() {
      const assets = join(process.cwd(), "../static/app/assets");
      if (!existsSync(assets)) return;
      for (const entry of readdirSync(assets)) {
        if (entry.startsWith("ort-wasm") && entry.endsWith(".wasm")) {
          rmSync(join(assets, entry));
        }
      }
    },
  };
}

/* The build lands inside the Python package, because the image ships one tree.
   Manifest mode lets the /app shell template find the hashed file names. */
export default defineConfig({
  plugins: [react(), dropDuplicateWasm()],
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
