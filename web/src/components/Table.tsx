import type { ReactNode } from 'react';
import { Skeleton } from './Card';

export interface Column {
  header: string;
  /** Fixed column width (CSS), the table uses table-layout: fixed so data never resizes it. */
  width: string;
}

export const ROW_HEIGHT = 'h-12';
export const SKELETON_ROWS = 4;

export function Table({ columns, children }: { columns: Column[]; children: ReactNode }) {
  return (
    <div className="overflow-hidden rounded-card border border-line-soft bg-surface">
      <table className="w-full table-fixed border-collapse text-left">
        <colgroup>
          {columns.map((column) => (
            <col key={column.header || column.width} style={{ width: column.width }} />
          ))}
        </colgroup>
        <thead>
          <tr className="h-10 border-b border-line-soft">
            {columns.map((column) => (
              <th
                key={column.header || column.width}
                className="truncate whitespace-nowrap px-4 text-label font-semibold uppercase tracking-label text-caption"
              >
                {column.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

export function Row({ children }: { children: ReactNode }) {
  return <tr className={`${ROW_HEIGHT} border-t border-line-soft first:border-t-0`}>{children}</tr>;
}

export function Cell({ children, className = '' }: { children?: ReactNode; className?: string }) {
  // overflow-visible cells hold controls (badges, buttons) that must never be clipped
  const clip = className.includes('overflow-visible') ? 'whitespace-nowrap' : 'truncate';
  return <td className={`${clip} px-4 text-body ${className}`}>{children}</td>;
}

/** Same row height and count as the loading placeholder of every table. */
export function SkeletonRows({ columns }: { columns: number }) {
  return (
    <>
      {Array.from({ length: SKELETON_ROWS }, (_, row) => (
        <tr key={`skeleton-${row}`} className={`${ROW_HEIGHT} border-t border-line-soft first:border-t-0`}>
          {Array.from({ length: columns }, (_, column) => (
            <td key={`skeleton-${row}-${column}`} className="px-4">
              <Skeleton className="h-4 w-3/4" />
            </td>
          ))}
        </tr>
      ))}
    </>
  );
}

export function EmptyRow({ columns, text }: { columns: number; text: string }) {
  return (
    <tr className={ROW_HEIGHT}>
      <td colSpan={columns} className="px-4 text-body text-caption">
        {text}
      </td>
    </tr>
  );
}
