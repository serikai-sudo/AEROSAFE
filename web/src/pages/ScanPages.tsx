import { useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { invalidateAfterScan, useCancelJob, useJobSlice, useScanJob, useStartScan } from '../api/queries';
import type { JobStatus } from '../api/types';
import { Badge, type BadgeTone } from '../components/Badge';
import { Button } from '../components/Button';
import { Card, KeyValue, Label, Skeleton } from '../components/Card';
import { ErrorCard } from '../components/ErrorCard';
import { PageHeader } from '../components/Layout';
import { SliceView, gridCaption } from '../components/SliceView';
import { STAGE_LABEL, fmtDate } from '../lib/format';

const STATUS: Record<JobStatus, { label: string; tone: BadgeTone }> = {
  running: { label: 'Идёт сбор', tone: 'solid' },
  done: { label: 'Сбор завершён', tone: 'soft' },
  cancelled: { label: 'Остановлено', tone: 'outline' },
  failed: { label: 'Ошибка', tone: 'outline' },
};

const crumbs = (partId: string) => [
  { label: 'Детали', to: '/' },
  { label: partId, to: `/parts/${encodeURIComponent(partId)}` },
  { label: 'Сканирование' },
];

/** /parts/:id/scan without a job: nothing starts on navigation, the operator presses Начать. */
export function ScanStartPage({ partId }: { partId: string }) {
  const start = useStartScan(partId);
  const navigate = useNavigate();
  const client = useQueryClient();
  const run = () =>
    start.mutate(undefined, {
      onSuccess: (job) => {
        void invalidateAfterScan(client, partId);
        navigate(`/parts/${encodeURIComponent(partId)}/scan/${job.job_id}`, { replace: true });
      },
    });
  return (
    <>
      <PageHeader
        crumbs={crumbs(partId)}
        title={`Сканирование ${partId}`}
        badge={<Badge tone="outline">Готов к сбору</Badge>}
        actions={
          <Button variant="primary" onClick={run} disabled={start.isPending}>
            Начать
          </Button>
        }
      />
      {start.error ? (
        <ErrorCard error={start.error} action={{ to: '/calibration', label: 'К калибровке' }} />
      ) : (
        <Card>
          <p className="text-body text-secondary">Сбор запускает имитацию прибора, результат сохранится в истории детали.</p>
        </Card>
      )}
    </>
  );
}

export function ScanProgressPage({ partId, jobId }: { partId: string; jobId: string }) {
  const job = useScanJob(jobId);
  const state = job.data;
  const live = useJobSlice(jobId, state?.has_live_slice ?? false);
  const cancel = useCancelJob(jobId);
  const navigate = useNavigate();
  const client = useQueryClient();
  const scanId = state?.status === 'done' ? state.scan_id : null;

  // Navigation and cache refresh happen once, when the job reports its stored scan.
  useEffect(() => {
    if (scanId === null) return;
    void invalidateAfterScan(client, partId);
    navigate(`/scans/${scanId}`);
  }, [scanId, client, partId, navigate]);

  if (job.error) {
    return (
      <>
        <PageHeader crumbs={crumbs(partId)} title={`Сканирование ${partId}`} />
        <ErrorCard error={job.error} action={{ to: `/parts/${encodeURIComponent(partId)}`, label: 'К детали' }} />
      </>
    );
  }

  const status = state ? STATUS[state.status] : undefined;
  const done = state?.stages_done ?? 0;
  const total = state?.stages_total ?? 4;
  const image = live.data;

  return (
    <>
      <PageHeader
        crumbs={crumbs(partId)}
        title={`Сканирование ${partId}`}
        badge={status ? <Badge tone={status.tone}>{status.label}</Badge> : <Skeleton className="h-6 w-24 rounded-pill" />}
        actions={
          <Button variant="secondary" onClick={() => cancel.mutate()} disabled={state?.status !== 'running' || cancel.isPending}>
            Остановить
          </Button>
        }
      />
      <div className="grid grid-cols-[minmax(0,1fr)_320px] gap-5">
        <Card>
          <h2 className="mb-3 h-5 text-body font-semibold">Живой срез, позиция {image?.position_index ?? 0}</h2>
          <SliceView image={image} topLeft={gridCaption(image)} bottomRight={image ? 'TFM, сетка 0.2 мм' : undefined} />
          <p className="mt-3 text-note text-caption">Яркая зона это кандидат в дефекты, решение принимает детекция после полного прохода.</p>
        </Card>
        <div className="flex flex-col gap-4">
          <Card>
            <Label>Прогресс прохода</Label>
            <p className="mt-1 h-9 text-title">
              {done} из {total} этапов
            </p>
            <div className="mt-2 h-2 overflow-hidden rounded-pill bg-line-soft">
              <div
                className="h-full w-full origin-left bg-ink transition-transform duration-300"
                style={{ transform: `scaleX(${total > 0 ? done / total : 0})` }}
              />
            </div>
            <p className="mt-2 h-4 truncate text-label text-caption">Этап: {state ? STAGE_LABEL[state.stage] : ''}</p>
          </Card>
          <Card>
            <Label>Статус</Label>
            <div className="mt-2">
              <KeyValue name="Калибровка" value={state ? `от ${fmtDate(state.calibrated_at)}` : ''} />
              <KeyValue name="Усреднение" value="1 импульс" />
              <KeyValue name="Температура воздуха" value="нет датчика" />
              <KeyValue name="Термокадр" value="не подключён" />
            </div>
          </Card>
          <Card>
            <Label>По завершении</Label>
            <p className="mt-2 h-10 text-body text-secondary">
              {state?.status === 'failed'
                ? `Сбор прервался: ${state.error ?? 'неизвестная ошибка'}.`
                : state?.status === 'cancelled'
                  ? 'Сбор остановлен, в историю ничего не записано.'
                  : 'Срез уйдёт в детекцию и сохранится в истории детали.'}
            </p>
            <Button
              variant="primary"
              className="mt-3"
              disabled={scanId === null}
              onClick={() => scanId && navigate(`/scans/${scanId}`)}
            >
              К результату
            </Button>
          </Card>
        </div>
      </div>
    </>
  );
}
