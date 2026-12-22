/// <reference types="vite/client" />

interface Window {
  /** DEV only: number of React commits, read by the layout-stability check. */
  __aerosafeCommits?: number;
}
