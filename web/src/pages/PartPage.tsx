import { Link, useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { invalidateAfterScan, usePartOverview, useSetBaseline, useStartScan } from '../api/queries';
import type { PartOverview } from '../api/types';
import { Badge, SimBadge, VerdictBadge } from '../components/Badge';
import { Button, ButtonLink, RowButton } from '../components/Button';
import { ErrorCard } from '../components/ErrorCard';
import { PageHeader } from '../components/Layout';
import { Metric } from '../components/Metric';
import { Cell, EmptyRow, Row, SkeletonRows, Table, type Column } from '../components/Table';
import { CHECKS, SOURCE_LABEL, VERDICT_LABEL, fmtDateTime, fmtSignedMm, plural, sentence } from '../lib/format';

const COLUMNS: Column[] = [
  { header: 'Дата', width: '16%' },
  { header: 'Источник', width: '19%' },
  { header: 'Дефекты', width: '10%' },
  { header: 'Макс. риск', width: '12%' },
  { header: 'Вердикт', width: '16%' },
  { header: 'Эталон', width: '17%' },
  { header: '', width: '10%' },
];

export const PDF_HINT = 'Появится со следующим обновлением';

function growthMetric(data: PartOverview): { value: string; note: string } {
  if (data.baseline_scan_id === null) return { value: 'нет', note: 'Эталон не выбран.' };
  if (data.growth_since_baseline_mm === null) return { value: 'нет', note: 'Нет пары дефектов с эталоном.' };
  return { value: fmtSignedMm(data.growth_since_baseline_mm), note: 'Наибольший рост среди пар.' };
}

function forecastMetric(data: PartOverview): { value: string; note: string } {
  const forecast = data.focus?.forecast;
  if (!forecast) return { value: 'нет', note: 'В последнем скане нет дефектов.' };
  if (forecast.scans_to_critical === null) return { value: 'нет', note: sentence(forecast.reason) };
  const n = forecast.scans_to_critical;
  return { value: `${n} ${plural(n, CHECKS)}`, note: `Рост ${forecast.slope_mm_per_scan.toFixed(2)} мм за скан.` };
}

export function PartPage({ partId }: { partId: string }) {
  const overview = usePartOverview(partId);
  const setBaseline = useSetBaseline(partId);
  const startScan = useStartScan(partId);
  const navigate = useNavigate();
  const client = useQueryClient();
  const data = overview.data;
  const enc = encodeURIComponent(partId);

  const scan = () =>
    startScan.mutate(undefined, {
      onSuccess: (job) => {
        void invalidateAfterScan(client, partId);
        navigate(`/parts/${enc}/scan/${job.job_id}`);
      },
    });

  const verdict = data?.latest_comparison?.verdict;
  const badge = verdict ? (
    <VerdictBadge verdict={verdict} />
  ) : data ? (
    <Badge tone="outline">{data.baseline_scan_id === null ? 'Эталон не выбран' : 'Нет сравнения'}</Badge>
  ) : null;
  const growth = data ? growthMetric(data) : undefined;
  const forecast = data ? forecastMetric(data) : undefined;

  if (overview.error) {
    return (
      <>
        <PageHeader crumbs={[{ label: 'Детали', to: '/' }, { label: partId }]} title={partId} />
        <ErrorCard error={overview.error} action={{ to: '/', label: 'К деталям' }} />
      </>
    );
  }

  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Детали', to: '/' }, { label: partId }]}
        title={partId}
        badge={badge}
        subtitle={data?.part.description ?? ''}
        actions={
          <>
            <ButtonLink variant="secondary" to={`/parts/${enc}/compare`}>
              Сравнить с эталоном
            </ButtonLink>
            <span title={PDF_HINT}>
              <Button variant="tertiary" disabled>
                Отчёт PDF
              </Button>
            </span>
            <Button variant="primary" onClick={scan} disabled={startScan.isPending}>
              Сканировать
            </Button>
          </>
        }
      />
      {startScan.error && (
        <div className="mb-6">
          <ErrorCard error={startScan.error} action={{ to: '/calibration', label: 'К калибровке' }} />
        </div>
      )}
      <div className="grid grid-cols-4 gap-4">
        <Metric label="Сканов в истории" value={data ? String(data.scans.length) : undefined} />
        <Metric label="Активных дефектов" value={data ? String(data.scans[0]?.defect_count ?? 0) : undefined} note={data ? 'В последнем скане.' : undefined} />
        <Metric label="Рост с эталона" value={growth?.value} note={growth?.note} />
        <Metric label="Прогноз" value={forecast?.value} note={forecast?.note} />
      </div>

      <h2 className="mb-3 mt-8 text-section">История сканов</h2>
      <Table columns={COLUMNS}>
        {data === undefined ? (
          <SkeletonRows columns={COLUMNS.length} />
        ) : data.scans.length === 0 ? (
          <EmptyRow columns={COLUMNS.length} text="Сканов пока нет, нажмите «Сканировать»." />
        ) : (
          data.scans.map(({ scan: s, defect_count, max_risk, verdict: v }) => (
            <Row key={s.scan_id}>
              <Cell className="font-semibold">{fmtDateTime(s.scanned_at)}</Cell>
              <Cell className="overflow-visible">
                <span className="inline-flex items-center gap-2">
                  {SOURCE_LABEL[s.source]}
                  {s.source === 'sim' && <SimBadge />}
                </span>
              </Cell>
              <Cell>{defect_count}</Cell>
              <Cell>{Math.round(max_risk)}</Cell>
              <Cell className="text-secondary">{v ? VERDICT_LABEL[v].toLowerCase() : 'нет сравнения'}</Cell>
              <Cell className="overflow-visible">
                {s.scan_id === data.baseline_scan_id ? (
                  <Badge tone="solid">Эталон</Badge>
                ) : (
                  <RowButton onClick={() => setBaseline.mutate(s.scan_id)} disabled={setBaseline.isPending}>
                    Сделать эталоном
                  </RowButton>
                )}
              </Cell>
              <Cell>
                <Link to={`/scans/${s.scan_id}`} className="text-secondary hover:text-ink">
                  Открыть
                </Link>
              </Cell>
            </Row>
          ))
        )}
      </Table>
      <p className="mt-3 text-note text-caption">Эталон выбирает оператор, автоматика его не назначает.</p>
      {setBaseline.error && (
        <div className="mt-4">
          <ErrorCard error={setBaseline.error} />
        </div>
      )}
    </>
  );
}
