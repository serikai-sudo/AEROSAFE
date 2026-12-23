import { useEffect, useMemo, useRef } from 'react';
import type { Defect, SliceImage, ThermalView } from '../api/types';

// The canvas has a fixed drawing buffer and the frame a fixed 16/9 aspect ratio, so the
// slice occupies the same box before, during and after loading.
const CANVAS_W = 640;
const CANVAS_H = 360;
const BOX_MARGIN_MM = 1.0;
const BOX_HEIGHT_MM = 3.0;

export interface SliceMarker {
  key: string;
  defect: Defect;
  label: string;
}

interface Mapping {
  x0: number;
  z0: number;
  scale: number;
  offsetX: number;
  offsetY: number;
  width: number;
  height: number;
}

/** Physical "contain" mapping: mm -> canvas px with equal scale on both axes. */
function mapping(image: SliceImage): Mapping {
  const xs = image.x_grid_mm;
  const zs = image.z_grid_mm;
  const x0 = xs[0] ?? 0;
  const z0 = zs[0] ?? 0;
  const xRange = (xs[xs.length - 1] ?? 1) - x0 || 1;
  const zRange = (zs[zs.length - 1] ?? 1) - z0 || 1;
  const scale = Math.min(CANVAS_W / xRange, CANVAS_H / zRange);
  const width = Math.round(xRange * scale);
  const height = Math.round(zRange * scale);
  return {
    x0,
    z0,
    scale,
    width,
    height,
    offsetX: Math.round((CANVAS_W - width) / 2),
    offsetY: Math.round((CANVAS_H - height) / 2),
  };
}

function draw(canvas: HTMLCanvasElement, image: SliceImage, map: Mapping): void {
  const context = canvas.getContext('2d');
  if (!context) return;
  context.fillStyle = '#141414';
  context.fillRect(0, 0, CANVAS_W, CANVAS_H);
  const rows = image.amplitudes;
  const nz = rows.length;
  const nx = rows[0]?.length ?? 0;
  if (nz === 0 || nx === 0 || map.width <= 0 || map.height <= 0) return;
  let peak = 0;
  for (const row of rows) for (const value of row) if (value > peak) peak = value;
  const pixels = context.createImageData(map.width, map.height);
  for (let py = 0; py < map.height; py += 1) {
    const iz = Math.min(nz - 1, Math.floor((py / map.height) * nz));
    const row = rows[iz] ?? [];
    for (let px = 0; px < map.width; px += 1) {
      const ix = Math.min(nx - 1, Math.floor((px / map.width) * nx));
      const level = peak > 0 ? Math.round((255 * Math.max(row[ix] ?? 0, 0)) / peak) : 0;
      const offset = (py * map.width + px) * 4;
      // grayscale on black: the darkest level is the page ink #141414 (20, 20, 20)
      const value = Math.max(level, 20);
      pixels.data[offset] = value;
      pixels.data[offset + 1] = value;
      pixels.data[offset + 2] = value;
      pixels.data[offset + 3] = 255;
    }
  }
  context.putImageData(pixels, map.offsetX, map.offsetY);
}

function pct(value: number, total: number): string {
  return `${((100 * value) / total).toFixed(3)}%`;
}

export function SliceView({
  image,
  markers = [],
  topLeft,
  bottomRight,
}: {
  image: SliceImage | undefined;
  markers?: SliceMarker[];
  topLeft?: string;
  bottomRight?: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const map = useMemo(() => (image ? mapping(image) : null), [image]);

  useEffect(() => {
    if (canvasRef.current && image && map) draw(canvasRef.current, image, map);
  }, [image, map]);

  return (
    <div className="relative aspect-video w-full overflow-hidden rounded-control bg-ink">
      {image ? (
        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className="absolute inset-0 h-full w-full"
          aria-label="Срез металла"
        />
      ) : (
        <div className="absolute inset-0 animate-pulse bg-ink" aria-hidden />
      )}
      {map &&
        markers.map(({ key, defect, label }) => {
          const widthMm = defect.size_mm + 2 * BOX_MARGIN_MM;
          const left = map.offsetX + (defect.x_mm - map.x0 - widthMm / 2) * map.scale;
          const top = map.offsetY + (defect.depth_mm - map.z0 - BOX_HEIGHT_MM / 2) * map.scale;
          return (
            <div
              key={key}
              className="absolute border border-surface"
              style={{
                left: pct(left, CANVAS_W),
                top: pct(top, CANVAS_H),
                width: pct(widthMm * map.scale, CANVAS_W),
                height: pct(BOX_HEIGHT_MM * map.scale, CANVAS_H),
              }}
            >
              <span className="absolute bottom-full left-0 mb-1 whitespace-nowrap text-label font-semibold text-surface">
                {label}
              </span>
            </div>
          );
        })}
      {topLeft && <span className="absolute left-3 top-2 text-label text-muted">{topLeft}</span>}
      {bottomRight && <span className="absolute bottom-2 right-3 text-label text-muted">{bottomRight}</span>}
    </div>
  );
}

export function gridCaption(image: SliceImage | undefined): string | undefined {
  if (!image) return undefined;
  const z = image.z_grid_mm;
  const x = image.x_grid_mm;
  const r = (v: number | undefined) => Math.round(v ?? 0).toString();
  return `глубина ${r(z[0])}..${r(z[z.length - 1])} мм, x ${r(x[0])}..${r(x[x.length - 1])} мм`;
}

// --- thermal frame (U9) ---------------------------------------------------------------------

interface FrameMapping {
  rows: number;
  cols: number;
  cell: number;
  offsetX: number;
  offsetY: number;
}

/** Pixel "contain" mapping of the thermal frame into the same 640x360 box as the slice. */
function frameMapping(view: ThermalView): FrameMapping {
  const rows = view.deltas_c.length;
  const cols = view.deltas_c[0]?.length ?? 0;
  const cell = rows > 0 && cols > 0 ? Math.floor(Math.min(CANVAS_W / cols, CANVAS_H / rows)) : 0;
  return {
    rows,
    cols,
    cell,
    offsetX: Math.round((CANVAS_W - cols * cell) / 2),
    offsetY: Math.round((CANVAS_H - rows * cell) / 2),
  };
}

function drawFrame(canvas: HTMLCanvasElement, view: ThermalView, map: FrameMapping): void {
  const context = canvas.getContext('2d');
  if (!context) return;
  context.fillStyle = '#141414';
  context.fillRect(0, 0, CANVAS_W, CANVAS_H);
  let peak = 0;
  for (const row of view.deltas_c) for (const value of row) if (value > peak) peak = value;
  view.deltas_c.forEach((row, r) => {
    row.forEach((delta, c) => {
      // grayscale by excess over the air, the darkest level is the page ink (20, 20, 20)
      const level = peak > 0 ? Math.round((255 * Math.max(delta, 0)) / peak) : 0;
      const value = Math.max(level, 20);
      context.fillStyle = `rgb(${value}, ${value}, ${value})`;
      context.fillRect(map.offsetX + c * map.cell, map.offsetY + r * map.cell, map.cell, map.cell);
    });
  });
}

export interface ThermalMarker {
  key: string;
  xMm: number;
  label: string;
}

/** Thermal frame in part coordinates: hot zones as boxes, ultrasonic defects as x lines. */
export function ThermalFrameView({
  view,
  markers = [],
  topLeft,
  bottomRight,
}: {
  view: ThermalView | undefined;
  markers?: ThermalMarker[];
  topLeft?: string;
  bottomRight?: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const map = useMemo(() => (view ? frameMapping(view) : null), [view]);

  useEffect(() => {
    if (canvasRef.current && view && map) drawFrame(canvasRef.current, view, map);
  }, [view, map]);

  const colPx = (xMm: number): number | null => {
    if (!view || !map) return null;
    const col = (xMm - view.offset_x_mm) / view.scale_mm_per_px;
    if (col < 0 || col > map.cols) return null;
    return map.offsetX + col * map.cell;
  };

  return (
    <div className="relative aspect-video w-full overflow-hidden rounded-control bg-ink">
      {view ? (
        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className="absolute inset-0 h-full w-full"
          aria-label="Термокадр"
        />
      ) : (
        <div className="absolute inset-0 animate-pulse bg-ink" aria-hidden />
      )}
      {view &&
        map &&
        view.zones.map((zone) => (
          <div
            key={`${zone.row_px}-${zone.col_px}`}
            className="absolute border border-surface"
            style={{
              left: pct(map.offsetX + zone.col_px * map.cell, CANVAS_W),
              top: pct(map.offsetY + zone.row_px * map.cell, CANVAS_H),
              width: pct(zone.width_px * map.cell, CANVAS_W),
              height: pct(zone.height_px * map.cell, CANVAS_H),
            }}
          >
            <span className="absolute left-0 top-full z-10 mt-1 whitespace-nowrap bg-ink px-1 text-label font-semibold text-surface">
              +{zone.max_delta_c.toFixed(1)} °C
            </span>
          </div>
        ))}
      {markers.map(({ key, xMm, label }) => {
        const left = colPx(xMm);
        if (left === null || !map) return null;
        return (
          <div
            key={key}
            className="absolute border-l border-dashed border-surface"
            style={{ left: pct(left, CANVAS_W), top: pct(map.offsetY, CANVAS_H), height: pct(map.rows * map.cell, CANVAS_H) }}
          >
            <span className="absolute left-1 top-1 whitespace-nowrap text-label font-semibold text-surface">{label}</span>
          </div>
        );
      })}
      {topLeft && <span className="absolute left-3 top-2 z-10 bg-ink px-1 text-label text-muted">{topLeft}</span>}
      {bottomRight && (
        <span className="absolute bottom-2 right-3 z-10 bg-ink px-1 text-label text-muted">{bottomRight}</span>
      )}
    </div>
  );
}

export function frameCaption(view: ThermalView | undefined): string | undefined {
  if (!view) return undefined;
  const cols = view.deltas_c[0]?.length ?? 0;
  const r = (v: number) => Math.round(v).toString();
  return `x ${r(view.offset_x_mm)}..${r(view.offset_x_mm + cols * view.scale_mm_per_px)} мм, нагрев над воздухом`;
}
