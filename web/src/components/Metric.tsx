import { Card, Label, Skeleton } from './Card';

/** Fixed-height metric card: label, value line and one reserved caption line. */
export function Metric({ label, value, note }: { label: string; value: string | undefined; note?: string }) {
  return (
    <Card className="h-[112px] py-4">
      <Label>{label}</Label>
      <div className="mt-1 flex h-9 items-center">
        {value === undefined ? <Skeleton className="h-7 w-24" /> : <p className="truncate text-title">{value}</p>}
      </div>
      <p className="h-4 truncate text-label text-caption" title={note}>
        {note ?? ''}
      </p>
    </Card>
  );
}
