import type { ReactNode } from 'react';

export function Card({
  children,
  className = '',
  dark = false,
}: {
  children: ReactNode;
  className?: string;
  dark?: boolean;
}) {
  const tone = dark ? 'bg-ink text-surface border-ink' : 'bg-surface text-ink border-line-soft';
  return <section className={`rounded-card border p-5 ${tone} ${className}`}>{children}</section>;
}

/** Uppercase caption with letter-spacing 0.04em. */
export function Label({ children, dark = false }: { children: ReactNode; dark?: boolean }) {
  return (
    <p className={`text-label uppercase tracking-label ${dark ? 'text-muted' : 'text-caption'}`}>{children}</p>
  );
}

export function KeyValue({ name, value }: { name: string; value: ReactNode }) {
  return (
    <div className="flex h-7 items-center justify-between gap-4 text-body">
      <span className="text-secondary">{name}</span>
      <span className="truncate font-semibold text-ink">{value}</span>
    </div>
  );
}

export function Skeleton({ className = '' }: { className?: string }) {
  return <div aria-hidden className={`animate-pulse rounded-control bg-line-soft ${className}`} />;
}
