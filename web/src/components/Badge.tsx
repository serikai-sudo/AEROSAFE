import type { MatchStatus, Verdict } from '../api/types';
import { STATUS_LABEL, VERDICT_LABEL } from '../lib/format';

export type BadgeTone = 'solid' | 'soft' | 'outline';

const TONE: Record<BadgeTone, string> = {
  solid: 'bg-ink text-surface border-ink',
  soft: 'bg-line-soft text-ink border-line-soft',
  outline: 'bg-surface text-secondary border-line',
};

export function Badge({ tone, children, title }: { tone: BadgeTone; children: string; title?: string }) {
  return (
    <span
      title={title}
      className={`inline-flex h-6 items-center whitespace-nowrap rounded-pill border px-2.5 text-label font-semibold ${TONE[tone]}`}
    >
      {children}
    </span>
  );
}

export const VERDICT_TONE: Record<Verdict, BadgeTone> = { stop: 'solid', watch: 'soft', ok: 'outline' };

export function VerdictBadge({ verdict, prefix = '' }: { verdict: Verdict; prefix?: string }) {
  const label = VERDICT_LABEL[verdict];
  return <Badge tone={VERDICT_TONE[verdict]}>{prefix ? `${prefix}${label.toLowerCase()}` : label}</Badge>;
}

const STATUS_TONE: Record<MatchStatus, BadgeTone> = {
  growing: 'solid',
  new: 'solid',
  stable: 'soft',
  gone: 'outline',
};

export function MatchStatusBadge({ status }: { status: MatchStatus }) {
  return <Badge tone={STATUS_TONE[status]}>{STATUS_LABEL[status]}</Badge>;
}

export function RiskBadge({ risk }: { risk: number }) {
  return <Badge tone="soft">{Math.round(risk).toString()}</Badge>;
}

/** CLAUDE.md: synthetic data is always labelled as synthetic. */
export function SimBadge() {
  return <Badge tone="outline">Имитация</Badge>;
}
