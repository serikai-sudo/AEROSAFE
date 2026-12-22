import type { ReactNode } from 'react';
import type { GrowthForecast, TrackPoint } from '../api/types';
import { fmtDayMonth } from '../lib/format';

// Fixed viewBox and CSS aspect ratio: the chart box exists before the data arrives.
const W = 600;
const H = 260;
const PAD = { left: 44, right: 16, top: 16, bottom: 32 };
const FORECAST_STEPS = 1;

export function ChartFrame({ children }: { children?: ReactNode }) {
  return (
    <div className="w-full" style={{ aspectRatio: `${W} / ${H}` }}>
      {children}
    </div>
  );
}

export function GrowthChart({
  points,
  forecast,
  criticalMm,
}: {
  points: TrackPoint[];
  forecast: GrowthForecast;
  criticalMm: number;
}) {
  const sizes = points.map((p) => p.size_mm);
  const last = sizes[sizes.length - 1] ?? 0;
  const hasForecast = forecast.scans_to_critical !== null && points.length > 0;
  const steps = points.length - 1 + (hasForecast ? FORECAST_STEPS : 0);
  const projected = last + forecast.slope_mm_per_scan * FORECAST_STEPS;
  const yMin = Math.max(0, Math.floor(Math.min(...sizes, last) - 0.5));
  const yMax = Math.max(criticalMm, ...sizes, hasForecast ? projected : 0);
  const x = (i: number) => PAD.left + (steps > 0 ? (i / steps) * (W - PAD.left - PAD.right) : (W - PAD.left - PAD.right) / 2);
  const y = (mm: number) => PAD.top + (1 - (mm - yMin) / (yMax - yMin || 1)) * (H - PAD.top - PAD.bottom);
  const path = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(p.size_mm).toFixed(1)}`).join(' ');
  const lastIndex = points.length - 1;

  return (
    <ChartFrame>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-full w-full" role="img" aria-label="Рост ширины пятна по сканам">
        <line x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={H - PAD.bottom} stroke="#D4D4D4" />
        <line x1={PAD.left} y1={H - PAD.bottom} x2={W - PAD.right} y2={H - PAD.bottom} stroke="#D4D4D4" />
        <line
          x1={PAD.left}
          y1={y(criticalMm)}
          x2={W - PAD.right}
          y2={y(criticalMm)}
          stroke="#A3A3A3"
          strokeDasharray="4 4"
        />
        <text x={PAD.left + 6} y={y(criticalMm) - 6} fontSize="12" fill="#737373">
          критический размер {criticalMm.toFixed(0)} мм
        </text>
        <text x={PAD.left - 8} y={y(criticalMm) + 4} fontSize="12" fill="#737373" textAnchor="end">
          {criticalMm.toFixed(0)}
        </text>
        <text x={PAD.left - 8} y={H - PAD.bottom + 4} fontSize="12" fill="#737373" textAnchor="end">
          {yMin.toFixed(1)}
        </text>
        {hasForecast && (
          <line
            x1={x(lastIndex)}
            y1={y(last)}
            x2={x(lastIndex + FORECAST_STEPS)}
            y2={y(projected)}
            stroke="#525252"
            strokeWidth="2"
            strokeDasharray="6 5"
          />
        )}
        <path d={path} fill="none" stroke="#141414" strokeWidth="2" />
        {points.map((p, i) => (
          <g key={p.scan_id}>
            <circle
              cx={x(i)}
              cy={y(p.size_mm)}
              r="5"
              fill={i === lastIndex ? '#141414' : '#FFFFFF'}
              stroke="#141414"
              strokeWidth="2"
            />
            <text x={x(i)} y={H - PAD.bottom + 20} fontSize="12" fill="#737373" textAnchor="middle">
              {fmtDayMonth(p.scanned_at)}
            </text>
          </g>
        ))}
      </svg>
    </ChartFrame>
  );
}
