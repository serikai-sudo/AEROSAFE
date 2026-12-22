import { useSearchParams } from 'react-router-dom';
import { useComparison, useGrowthSettings, usePartOverview, useSlice, useTrack } from '../api/queries';
import type { ComparisonReport, MatchedDefect } from '../api/types';
import { MatchStatusBadge, VerdictBadge } from '../components/Badge';
import { Button } from '../components/Button';
import { Card, KeyValue, Label, Skeleton } from '../components/Card';
import { ErrorCard } from '../components/ErrorCard';
import { ChartFrame, GrowthChart } from '../components/GrowthChart';
import { PageHeader } from '../components/Layout';
import { SliceView } from '../components/SliceView';
import { Cell, EmptyRow, Row, SkeletonRows, Table, type Column } from '../components/Table';
import { CHECKS, POINTS, defectLabel, fmtDate, fmtMm, fmtSignedMm, plural, sentence } from '../lib/format';
import { PDF_HINT } from './PartPage';

const COLUMNS: Column[] = [
  { header: 'Пара', width: '12%' },
  { header: 'Эталон', width: '24%' },
  { header: 'Текущий', width: '24%' },
  { header: 'Расстояние', width: '20%' },
  { header: 'Статус', width: '20%' },
];

/** The pair the chart follows: a growing pair first, else the riskiest current defect. */
function focusMatch(report: ComparisonReport | undefined): MatchedDefect | null {
  if (!report) return null;
  const withCurrent = report.matches.filter((m) => m.current_defect !== null);
  const growing = withCurrent.filter((m) => m.status === 'growing');
  const pool = growing.length > 0 ? growing : withCurrent;
  return pool.reduce<MatchedDefect | null>(
    (best, m) => (best === null || (m.current_defect?.risk_score ?? 0) > (best.current_defect?.risk_score ?? 0) ? m : best),
    null,
  );
}

const width = (d: { size_mm: number } | null) => (d ? `ширина ${fmtMm(d.size_mm)}` : 'нет');

export function ComparePage({ partId }: { partId: string }) {
  const [params] = useSearchParams();
  const overview = usePartOverview(partId);
  const scanId = params.get('scan') ?? overview.data?.scans[0]?.scan.scan_id ?? null;
  const comparison = useComparison(partId, scanId);
  const report = comparison.data;
  const settings = useGrowthSettings();
  const baselineSlice = useSlice(report?.baseline_scan_id ?? null);
  const currentSlice = useSlice(report ? scanId : null);
  const focus = focusMatch(report);
  const focusIndex = focus && report ? report.matches.indexOf(focus) : -1;
  const track = useTrack(partId, focus?.current_defect ?? null);
  const enc = encodeURIComponent(partId);

  const crumbs = [{ label: 'Детали', to: '/' }, { label: partId, to: `/parts/${enc}` }, { label: 'Сравнение' }];
  const pdf = (
    <span title={PDF_HINT}>
      <Button variant="primary" disabled>
        Отчёт PDF
      </Button>
    </span>
  );
  const blockingError = overview.error ?? comparison.error;
  if (blockingError) {
    return (
      <>
        <PageHeader crumbs={crumbs} title="Сравнение с эталоном" actions={pdf} />
        <ErrorCard error={blockingError} action={{ to: `/parts/${enc}`, label: 'К карточке детали' }} />
      </>
    );
  }
  if (overview.data && scanId === null) {
    return (
      <>
        <PageHeader crumbs={crumbs} title="Сравнение с эталоном" actions={pdf} />
        <Card className="flex min-h-[132px] items-center">
          <p className="text-body text-secondary">У детали ещё нет сканов, сравнивать нечего.</p>
        </Card>
      </>
    );
  }

  const scanDate = (id: string | undefined) => {
    const row = overview.data?.scans.find((s) => s.scan.scan_id === id);
    return row ? fmtDate(row.scan.scanned_at) : '';
  };
  const baseDefects = report?.matches.map((m) => m.baseline_defect).filter((d) => d !== null) ?? [];
  const curDefects = report?.matches.map((m) => m.current_defect).filter((d) => d !== null) ?? [];
  const label = focusIndex >= 0 ? defectLabel(focusIndex) : 'D1';
  const caption = (d: { size_mm: number; risk_score: number } | null | undefined) =>
    d ? `${label}: ширина ${fmtMm(d.size_mm)}, риск ${Math.round(d.risk_score)}` : undefined;

  const growthSettings = settings.data;
  const base = focus?.baseline_defect ?? null;
  const cur = focus?.current_defect ?? null;
  const cv = overview.data?.scans.find((s) => s.scan.scan_id === scanId)?.scan.calibration.repeatability_cv ?? null;
  const thresholdMm =
    growthSettings && base
      ? Math.max(growthSettings.growth_min_delta_mm, growthSettings.growth_significance_factor * (cv ?? 0) * base.size_mm)
      : null;
  const forecast = track.data?.forecast;

  return (
    <>
      <PageHeader
        crumbs={crumbs}
        title="Сравнение с эталоном"
        badge={report ? <VerdictBadge verdict={report.verdict} prefix="Вердикт: " /> : <Skeleton className="h-6 w-40 rounded-pill" />}
        actions={pdf}
      />
      <div className="grid grid-cols-2 gap-5">
        <Card>
          <h2 className="h-5 text-body font-semibold">Эталон, {scanDate(report?.baseline_scan_id)}</h2>
          <p className="mb-3 h-4 text-label text-caption">выбран оператором</p>
          <SliceView image={baselineSlice.data} topLeft={caption(base ?? baseDefects[0])} />
        </Card>
        <Card>
          <h2 className="h-5 text-body font-semibold">Текущий скан, {scanDate(scanId ?? undefined)}</h2>
          <p className="mb-3 h-4 truncate text-label text-caption">
            {report
              ? report.registration_applied
                ? `совмещение по фазовой корреляции, сдвиг x ${report.shift_x_mm.toFixed(1)} мм`
                : 'совмещение не применялось: на одном из срезов нет дефектов'
              : ''}
          </p>
          <SliceView
            image={currentSlice.data}
            topLeft={caption(cur ?? curDefects[0])}
            markers={(report?.matches ?? []).flatMap((m, index) =>
              m.current_defect !== null && (m.status === 'growing' || m.status === 'new')
                ? [{ key: `${index}`, defect: m.current_defect, label: '' }]
                : [],
            )}
          />
        </Card>
      </div>

      <div className="mt-5 grid grid-cols-[minmax(0,1fr)_340px] gap-5">
        <Card>
          <h2 className="mb-3 h-5 text-body font-semibold">Рост ширины пятна {label} по сканам</h2>
          {track.data && growthSettings ? (
            <GrowthChart points={track.data.points} forecast={track.data.forecast} criticalMm={growthSettings.critical_size_mm} />
          ) : focus === null && report ? (
            <ChartFrame>
              <div className="flex h-full items-center justify-center text-body text-caption">В текущем скане нет дефекта для трека.</div>
            </ChartFrame>
          ) : (
            <ChartFrame>
              <Skeleton className="h-full w-full" />
            </ChartFrame>
          )}
          <p className="mt-3 text-note text-caption">Пунктир это линейный прогноз, точки это измеренные сканы.</p>
        </Card>
        <div className="flex flex-col gap-4">
          <Card dark className="h-[184px] overflow-hidden">
            <Label dark>Прогноз</Label>
            <p className="mt-1 line-clamp-2 h-[72px] text-title">
              {forecast
                ? forecast.scans_to_critical !== null
                  ? `Осталось ${forecast.scans_to_critical} ${plural(forecast.scans_to_critical, CHECKS)}`
                  : 'Прогноза нет'
                : ''}
            </p>
            <p className="mt-2 line-clamp-2 text-note text-muted">
              {forecast
                ? forecast.scans_to_critical !== null
                  ? `Рост ${forecast.slope_mm_per_scan.toFixed(2)} мм за скан, прогноз построен по ${forecast.n_points} ${plural(forecast.n_points, POINTS)}.`
                  : sentence(forecast.reason)
                : ''}
            </p>
          </Card>
          <Card className="h-[168px] overflow-hidden">
            <Label>Значимость</Label>
            <div className="mt-2">
              <KeyValue name="Рост с эталона" value={base && cur ? fmtSignedMm(cur.size_mm - base.size_mm) : 'нет пары'} />
              <KeyValue name="Порог значимости" value={thresholdMm !== null ? fmtMm(thresholdMm) : 'нет пары'} />
            </div>
            <p className="mt-2 text-note text-caption">
              {focus?.status === 'growing'
                ? 'Рост выше разброса повторяемости, поэтому он считается реальным.'
                : focus?.status === 'stable'
                  ? 'Изменение в пределах разброса повторяемости, дефект считается стабильным.'
                  : 'Дефект без пары в эталоне, значимость роста не оценивается.'}
            </p>
          </Card>
        </div>
      </div>

      <h2 className="mb-3 mt-8 text-section">Сопоставление дефектов</h2>
      <Table columns={COLUMNS}>
        {report === undefined ? (
          <SkeletonRows columns={COLUMNS.length} />
        ) : report.matches.length === 0 ? (
          <EmptyRow columns={COLUMNS.length} text="Ни в эталоне, ни в текущем скане дефектов нет." />
        ) : (
          report.matches.map((match, index) => (
            <Row key={`${match.baseline_defect?.id ?? 'none'}-${match.current_defect?.id ?? 'none'}`}>
              <Cell className="font-semibold">{defectLabel(index)}</Cell>
              <Cell>{width(match.baseline_defect)}</Cell>
              <Cell>{width(match.current_defect)}</Cell>
              <Cell>{match.distance_mm !== null ? fmtMm(match.distance_mm) : 'нет'}</Cell>
              <Cell>
                <MatchStatusBadge status={match.status} />
              </Cell>
            </Row>
          ))
        )}
      </Table>
      {overview.data && <p className="mt-3 text-note text-caption">Чужие детали в сравнение не попадают, эталон выбран оператором.</p>}
    </>
  );
}
