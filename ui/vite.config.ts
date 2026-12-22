import { execFile } from 'node:child_process'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv, type Plugin } from 'vite'

/** Answers `/history/` as the app does, from this checkout's own tool. */
const history: Plugin = {
  name: 'stowaway-history',
  configureServer(server) {
    server.middlewares.use('/history', (request, response) => {
      const url = new URL(request.url ?? '/', 'http://localhost')
      const options = [...url.searchParams].map(([name, value]) => `--${name}=${value}`)
      execFile('python3', ['-B', '../tools/stowaway_history.py', url.pathname.slice(1), ...options],
        { cwd: import.meta.dirname, maxBuffer: 1 << 26 }, (error, stdout) => {
          response.writeHead(error ? 500 : 200, { 'Content-Type': 'application/json' }).end(stdout || '{}')
        })
    })
  },
}

// `npm run dev` serves the page itself and passes /v1 on to a running Stowaway:
// STOWAWAY_URL=http://127.0.0.1:8099 npm run dev
export default defineConfig(({ mode }) => {
  const target = loadEnv(mode, '.', 'STOWAWAY_').STOWAWAY_URL ?? 'http://127.0.0.1:8081'
  return {
    plugins: [react(), history],
    server: { proxy: { '/v1': { target, changeOrigin: true } } },
  }
})
