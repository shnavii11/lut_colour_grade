import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/grade": "http://localhost:8000",
      "/healthz": "http://localhost:8000",
    },
  },
  assetsInclude: ["**/*.frag", "**/*.vert"],
});
