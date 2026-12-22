// Fonts first: Inter is bundled locally (font-display: swap) and loaded before the first render.
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import './index.css';

import { QueryClient, QueryClientProvider, keepPreviousData } from '@tanstack/react-query';
import { Profiler, StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { shouldRetry } from './api/client';
import { App } from './App';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      placeholderData: keepPreviousData,
      refetchOnWindowFocus: false,
      refetchOnReconnect: false,
      staleTime: 10_000,
      retry: shouldRetry,
      retryDelay: 1000,
    },
    mutations: { retry: false },
  },
});

function countCommits(): void {
  window.__aerosafeCommits = (window.__aerosafeCommits ?? 0) + 1;
}

/** DEV only: counts React commits so the layout check can prove there are no idle re-renders. */
function DevProfiler({ children }: { children: ReactNode }) {
  if (!import.meta.env.DEV) return <>{children}</>;
  return (
    <Profiler id="app" onRender={countCommits}>
      {children}
    </Profiler>
  );
}

const root = document.getElementById('root');
if (!root) throw new Error('root element is missing');

createRoot(root).render(
  <StrictMode>
    <DevProfiler>
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    </DevProfiler>
  </StrictMode>,
);
