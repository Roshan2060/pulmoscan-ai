import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

if (process.env.VERCEL && !/^https:\/\/[^/\s]+\/?$/.test(process.env.VITE_API_URL || "")) {
  throw new Error("Set VITE_API_URL to the HTTPS origin of the Render service.");
}

export default defineConfig({
  plugins: [react(), tailwindcss()],

  resolve: {
    dedupe: ["react", "react-dom"],
  },
});
