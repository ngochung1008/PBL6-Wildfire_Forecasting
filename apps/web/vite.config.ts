import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VNFIRE_API_URL ?? 'http://127.0.0.1:8000', // đổi cổng API: VNFIRE_API_URL=http://127.0.0.1:8001
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
