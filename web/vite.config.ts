import { defineConfig } from 'vite';

// The FastAPI backend runs on :8000; the browser talks to it through /api (no CORS needed).
const api = {
  '/api': {
    target: 'http://127.0.0.1:8000',
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api/, ''),
  },
};

export default defineConfig({
  // JSX is compiled by esbuild with the automatic runtime; no React plugin is needed.
  esbuild: { jsx: 'automatic' },
  server: { proxy: api },
  preview: { proxy: api },
  build: {
    rollupOptions: {
      onwarn(warning, warn) {
        // "use client" directives of react-query and react-router only matter for React
        // Server Components; this SPA has none, so exactly this warning code is dropped.
        if (warning.code === 'MODULE_LEVEL_DIRECTIVE' && warning.message.includes('"use client"')) return;
        warn(warning);
      },
    },
  },
});
