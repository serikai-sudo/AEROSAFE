import { ApiError } from '../api/client';
import { useCalibration, useCalibrationStep, useDepthCheck } from '../api/queries';
import type { CalibrationStep } from '../api/types';
import { Badge } from '../components/Badge';
import { Button, ButtonLink, type ButtonVariant } from '../components/Button';
import { Card, KeyValue, Skeleton } from '../components/Card';
import { ErrorCard, explain } from '../components/ErrorCard';
import { PageHeader } from '../components/Layout';
import { fmtDate } from '../lib/format';

const STEPS: { step: CalibrationStep; title: string; text: string; button: string; variant: ButtonVariant }[] = [
  {
    step: 'two-plates',
    title: 'Шаг 1. Скорость и задержка',
    text: 'Два скана эталонных пластин разной толщины дают оба параметра сразу.',
    button: 'Запустить по двум пластинам',
    variant: 'primary',
  },
  {
    step: 'threshold',
    title: 'Шаг 2. Порог детекции',
    text: 'Три скана чистого эталона задают порог, выше которого отметка считается дефектом.',
    button: 'Настроить порог',
    variant: 'secondary',
  },
  {
    step: 'repeatability',
    title: 'Шаг 3. Повторяемость',
    text: 'Пять сканов одного образца измеряют разброс, он становится порогом значимости роста.',
    button: 'Измерить повторяемость',
    variant: 'tertiary',
  },
];

function StepCard({ step, title, text, button, variant }: (typeof STEPS)[number]) {
  const run = useCalibrationStep(step);
  const status = run.isPending
    ? 'Идёт расчёт на имитации пластин.'
    : run.error
      ? `${explain(run.error).title}: ${explain(run.error).text}`
      : run.isSuccess
        ? 'Готово, параметры обновлены.'
        : '';
  return (
    <Card className="min-h-[148px]">
      <h3 className="text-body font-semibold">{title}</h3>
      <p className="mt-1 h-9 text-note text-secondary">{text}</p>
      <div className="mt-2 flex items-center gap-3">
        <Button variant={variant} onClick={() => run.mutate()} disabled={run.isPending} aria-busy={run.isPending}>
          {button}
        </Button>
        <p className="min-w-0 flex-1 text-label text-caption" role="status">
          {status}
        </p>
      </div>
    </Card>
  );
}

export function CalibrationPage() {
  const calibration = useCalibration();
  const missing = calibration.error instanceof ApiError && calibration.error.code === 'calibration_missing';
  const params = calibration.data;
  const depth = useDepthCheck(params !== undefined);
  const check = depth.data;

  const badge = params ? (
    <Badge tone="outline">{`Действует от ${fmtDate(params.calibrated_at)}`}</Badge>
  ) : missing ? (
    <Badge tone="solid">Не выполнена</Badge>
  ) : (
    <Skeleton className="h-6 w-40 rounded-pill" />
  );
  const value = (text: string | undefined) => (params ? text : missing ? 'нет' : '');

  return (
    <>
      <PageHeader
        title="Калибровка"
        badge={badge}
        subtitle="Прибор настраивается по эталонным пластинам известной толщины перед рабочими сканами."
      />
      {calibration.error && !missing && (
        <div className="mb-5">
          <ErrorCard error={calibration.error} />
        </div>
      )}
      <div className="grid grid-cols-2 gap-5">
        <Card>
          <h2 className="mb-2 text-body font-semibold">Текущие параметры</h2>
          <KeyValue name="Скорость звука" value={value(params && `${Math.round(params.sound_speed_m_s)} м/с`)} />
          <KeyValue name="Задержка электроники" value={value(params && `${(params.electronics_delay_s * 1e6).toFixed(2)} мкс`)} />
          <KeyValue name="Порог детекции" value={value(params?.detection_threshold.toFixed(1))} />
          <KeyValue
            name="Повторяемость, CV"
            value={value(params && (params.repeatability_cv === null ? 'не измерена' : `${(params.repeatability_cv * 100).toFixed(2)}%`))}
          />
          <KeyValue name="Источник" value={value(params?.source)} />
          <p className="mt-3 h-9 text-note text-caption">
            {missing ? 'Калибровка не выполнена, начните с шага 1.' : 'Пластины и сканы калибровки синтетические, это имитация прибора.'}
          </p>
        </Card>
        <div className="flex flex-col gap-4">
          {STEPS.map((step) => (
            <StepCard key={step.step} {...step} />
          ))}
        </div>
      </div>
      <Card className="mt-5 flex h-[76px] items-center justify-between gap-6">
        <div className="flex min-w-0 items-center gap-4">
          <h2 className="shrink-0 text-body font-semibold">Проверка глубины</h2>
          <p className="truncate text-note text-secondary">
            {check
              ? `Дно контрольной пластины ${check.reference_mm.toFixed(0)} мм измерено как ${check.measured_mm.toFixed(2)} мм, ${check.passed ? 'калибровка пригодна' : 'калибровку нужно повторить'}.`
              : missing
                ? 'Проверка станет доступна после калибровки.'
                : depth.error
                  ? `${explain(depth.error).title}.`
                  : ''}
          </p>
        </div>
        <ButtonLink variant="primary" to="/">
          К деталям
        </ButtonLink>
      </Card>
    </>
  );
}
