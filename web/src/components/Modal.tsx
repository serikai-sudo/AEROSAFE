import { useLayoutEffect, type ReactNode } from 'react';

/** Locks page scroll without moving it: html keeps its stable scrollbar gutter; where
 * scrollbar-gutter is unsupported the scrollbar width is compensated with padding. */
function useScrollLock(): void {
  useLayoutEffect(() => {
    const html = document.documentElement;
    const previousOverflow = html.style.overflow;
    const previousPadding = html.style.paddingRight;
    if (!CSS.supports('scrollbar-gutter', 'stable')) {
      const scrollbarPx = window.innerWidth - html.clientWidth;
      html.style.paddingRight = `${scrollbarPx}px`;
    }
    html.style.overflow = 'hidden';
    return () => {
      html.style.overflow = previousOverflow;
      html.style.paddingRight = previousPadding;
    };
  }, []);
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useScrollLock();
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center" role="dialog" aria-modal aria-label={title}>
      <div className="absolute inset-0 bg-ink opacity-40" onClick={onClose} aria-hidden />
      <div className="relative w-[440px] rounded-card border border-line-soft bg-surface p-6">
        <h2 className="text-section">{title}</h2>
        <div className="mt-4">{children}</div>
      </div>
    </div>
  );
}
