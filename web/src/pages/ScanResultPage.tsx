import { ApiError } from '../api/client';
import { useComparison, useScan, useSlice, useTrack } from '../api/queries';
import type { Defect } from '../api/types';
import { Badge, RiskBadge, SimBadge, VerdictBadge } from '../components/Badge';
import { Button, ButtonLink, buttonClass } from '../components/Button';
import { Card, KeyValue, Label, Skeleton } from '../components/Card';
import { ErrorCard } from '../components/ErrorCard';
import { PageHeader } from '../components/Layout';
import { SliceView, gridCaption } from '../components/SliceView';
import { Cell, EmptyRow, Row, SkeletonRows, Table, type Column } from '../components/Table';
import { DECISION, SOURCE_LABEL, defectLabel, fmtDateTime, fmtMm, sentence } from '../lib/format';

const COLUMNS: Column[] = [
  { header: 'ID', width: '8%' },
  { header: 'Позиция x', width: '13%' },
  { header: 'Глубина', width: '13%' },
  { header: 'Ширина пятна', width: '15%' },
  { header: 'Амплитуда', width: '14%' },
  { header: 'Термоканал', width: '22%' },
  { header: 'Риск', width: '15%' },
];

function topDefect(defects: Defect[]): Defect | null {
  return defects.reduce<Defect | null>((best, d) => (best === null || d.risk_score > best.risk_score ? d : best), null);
}

export function ScanResultPage({ scanId }: { scanId: string }) {
  const scan = useScan(scanId);
  const meta = scan.data;
  const partId = meta?.part_id ?? null;
  const slice = useSlice(meta ? scanId : null);
  const comparison = useComparison(partId, meta ? scanId : null);
  const top = meta ? topDefect(meta.detection.defects) : null;
  const track = useTrack(partId, top);

  if (scan.error) {
    return (
      <>
        <PageHeader crumbs={[{ label: 'Детали', to: '/' }, { label: 'Скан' }]} title="Результат скана" />
        <ErrorCard error={scan.error} action={{ to: '/', label: 'К деталям' }} />
      </>
    );
  }

  const defects = meta?.detection.defects ?? [];
  const report = comparison.data;
  const comparisonError = comparison.error;
  const baselineMissing = comparisonError instanceof ApiError && comparisonError.code === 'baseline_missing';
  const partEnc = encodeURIComponent(partId ?? '');

  const badge = report ? (
    <VerdictBadge verdict={report.verdict} prefix="Вердикт: " />
  ) : comparisonError ? (
    <Badge tone="outline">{baselineMissing ? 'Вердикт: эталон не выбран' : 'Вердикт: нет сравнения'}</Badge>
  ) : (
    <Skeleton className="h-6 w-40 rounded-pill" />
  );

  const forecast = track.data?.forecast;
  const decisionTitle = report ? DECISION[report.verdict] : comparisonError ? 'Решение после выбора эталона' : '';
  const decisionNote = report
    ? defects.length === 0
      ? 'Дефектов нет, рост не отслеживается.'
      : sentence(forecast?.reason ?? '')
    : baselineMissing
      ? 'Сравнение с эталоном невозможно, оператор не выбрал эталон.'
      : comparisonError
        ? 'Сравнение с эталоном не удалось.'
        : '';

  return (
    <>
      <PageHeader
        crumbs={[
          { label: 'Детали', to: '/' },
          { label: partId ?? '', to: partId ? `/parts/${partEnc}` : undefined },
          { label: meta ? `Скан ${fmtDateTime(meta.scanned_at)}` : 'Скан' },
        ]}
        title="Результат скана"
        badge={badge}
        actions={
          <>
            <ButtonLink variant="secondary" to={`/parts/${partEnc}/compare?scan=${scanId}`}>
              Сравнить с эталоном
            </ButtonLink>
            {partId ? (
              <a href={`/api/parts/${partEnc}/report.pdf`} target="_blank" rel="noopener noreferrer" className={buttonClass('primary')}>
                Отчёт PDF
              </a>
            ) : (
              <Button variant="primary" disabled>
                Отчёт PDF
              </Button>
            )}
          </>
        }
      />
      <div className="grid grid-cols-[minmax(0,1fr)_340px] gap-5">
        <Card>
          <div className="mb-3 flex h-8 items-center justify-between">
            <h2 className="text-body font-semibold">Срез металла, TFM</h2>
            <div className="flex gap-2">
              <span className="inline-flex h-8 items-center rounded-pill border border-ink bg-ink px-3 text-label font-semibold text-surface">
                Ультразвук
              </span>
              <button
                type="button"
                disabled
                title="Термоканал появится со следующим этапом"
                className="inline-flex h-8 cursor-not-allowed items-center rounded-pill border border-ink bg-surface px-3 text-label font-semibold text-ink opacity-50"
              >
                Термоканал
              </button>
            </div>
          </div>
          <SliceView
            image={slice.data}
            markers={defects.map((defect, index) => ({
              key: defect.id,
              defect,
              label: `${defectLabel(index)}, риск ${Math.round(defect.risk_score)}`,
            }))}
            topLeft={gridCaption(slice.data)}
          />
          <p className="mt-3 flex h-5 items-center gap-2 text-note text-secondary">
            <span className="inline-block h-2 w-2 rounded-pill bg-ink" aria-hidden />
            Термоканал не подключён, согласие каналов не проверено.
          </p>
        </Card>
        <div className="flex flex-col gap-4">
          <Card dark className="h-[220px] overflow-hidden">
            <Label dark>Решение</Label>
            <p className="mt-1 line-clamp-3 h-[108px] text-title">{decisionTitle}</p>
            <p className="mt-2 line-clamp-2 text-note text-muted">{decisionNote}</p>
          </Card>
          <Card>
            <Label>Параметры скана</Label>
            <div className="mt-2">
              <KeyValue name="Позиция решётки" value={meta ? String(meta.position_index) : ''} />
              <KeyValue name="Скорость звука" value={meta ? `${Math.round(meta.calibration.sound_speed_m_s)} м/с` : ''} />
              <KeyValue
                name="Задержка электроники"
                value={meta ? `${(meta.calibration.electronics_delay_s * 1e6).toFixed(2)} мкс` : ''}
              />
              <KeyValue name="Порог детекции" value={meta ? meta.calibration.detection_threshold.toFixed(1) : ''} />
              <KeyValue
                name="Источник"
                value={
                  meta ? (
                    <span className="inline-flex items-center gap-2">
                      {SOURCE_LABEL[meta.source]}
                      {meta.source === 'sim' && <SimBadge />}
                    </span>
                  ) : (
                    ''
                  )
                }
              />
            </div>
          </Card>
        </div>
      </div>

      <h2 className="mb-3 mt-8 text-section">Дефекты</h2>
      <Table columns={COLUMNS}>
        {meta === undefined ? (
          <SkeletonRows columns={COLUMNS.length} />
        ) : defects.length === 0 ? (
          <EmptyRow columns={COLUMNS.length} text="Детекция не нашла дефектов в зоне анализа." />
        ) : (
          defects.map((defect, index) => (
            <Row key={defect.id}>
              <Cell className="font-semibold">{defectLabel(index)}</Cell>
              <Cell>{fmtMm(defect.x_mm)}</Cell>
              <Cell>{fmtMm(defect.depth_mm)}</Cell>
              <Cell>{fmtMm(defect.size_mm)}</Cell>
              <Cell>{defect.peak_amplitude.toFixed(1)}</Cell>
              <Cell className="text-caption">нет данных</Cell>
              <Cell>
                <RiskBadge risk={defect.risk_score} />
              </Cell>
            </Row>
          ))
        )}
      </Table>
      <p className="mt-3 text-note text-caption">Ширина пятна это размер отметки на изображении, не длина трещины.</p>
      {comparisonError && !baselineMissing && (
        <div className="mt-4">
          <ErrorCard error={comparisonError} />
        </div>
      )}
    </>
  );
}
