import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发时 Vite 跑在 5173，接口与静态产物代理到 Go 服务（默认 8080）。
// 生产环境由 Gin 直接托管 web/dist，不需要 Vite。
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8080',
      '/uploads': 'http://127.0.0.1:8080',
      '/audio': 'http://127.0.0.1:8080',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
