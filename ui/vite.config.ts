import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// `npm run dev` serves the page itself and passes /v1 on to a running Stowaway:
// STOWAWAY_URL=http://127.0.0.1:8099 npm run dev
export default defineConfig(({ mode }) => {
  const target = loadEnv(mode, '.', 'STOWAWAY_').STOWAWAY_URL ?? 'http://127.0.0.1:8081'
  return {
    plugins: [react()],
    server: { proxy: { '/v1': { target, changeOrigin: true } } },
  }
})
