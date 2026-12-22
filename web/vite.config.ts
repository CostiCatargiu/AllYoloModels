import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// `npm run build` writes into the Python package, so `allyolo serve` can serve it without Node.
export default defineConfig({
  plugins: [react()],
  build: { outDir: '../allyolo/web/static', emptyOutDir: true },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
})
