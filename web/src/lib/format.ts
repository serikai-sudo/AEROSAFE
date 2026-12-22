import type { JobStage, MatchStatus, RecordingSource, Verdict } from '../api/types';

const dateTime = new Intl.DateTimeFormat('ru-RU', {
  day: '2-digit',
  month: '2-digit',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});
const date = new Intl.DateTimeFormat('ru-RU', { day: '2-digit', month: '2-digit', year: 'numeric' });
const dayMonth = new Intl.DateTimeFormat('ru-RU', { day: '2-digit', month: '2-digit' });

export const fmtDateTime = (iso: string): string => dateTime.format(new Date(iso)).replace(',', '');
export const fmtDate = (iso: string): string => date.format(new Date(iso));
export const fmtDayMonth = (iso: string): string => dayMonth.format(new Date(iso));
export const fmtMm = (value: number): string => `${value.toFixed(1)} мм`;
export const fmtSignedMm = (value: number): string => `${value >= 0 ? '+' : ''}${value.toFixed(1)} мм`;

/** Russian plural: plural(5, ['проверка', 'проверки', 'проверок']) -> 'проверок'. */
export function plural(n: number, forms: readonly [string, string, string]): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return forms[0];
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 10 || mod100 >= 20)) return forms[1];
  return forms[2];
}

export const CHECKS = ['проверка', 'проверки', 'проверок'] as const;
export const POINTS = ['точке', 'точкам', 'точкам'] as const;

export const VERDICT_LABEL: Record<Verdict, string> = {
  ok: 'Годен',
  watch: 'Под наблюдением',
  stop: 'Стоп',
};

export const DECISION: Record<Verdict, string> = {
  ok: 'Допустить к эксплуатации',
  watch: 'Допустить с повторной проверкой',
  stop: 'Отстранить до решения инженера',
};

export const STATUS_LABEL: Record<MatchStatus, string> = {
  growing: 'Растёт',
  stable: 'Стабилен',
  new: 'Новый',
  gone: 'Пропал',
};

export const SOURCE_LABEL: Record<RecordingSource, string> = {
  hardware: 'прибор',
  file: 'файл',
  sim: 'симулятор',
};

export const STAGE_LABEL: Record<JobStage, string> = {
  queued: 'в очереди',
  acquire: 'сбор FMC',
  tfm: 'построение среза TFM',
  detect: 'детекция',
  save: 'сохранение в историю',
  finished: 'завершено',
};

/** D1, D2, ... in the order the detection reported the defects. */
export const defectLabel = (index: number): string => `D${index + 1}`;

/** Backend reasons are one lowercase line: show them as a sentence. */
export function sentence(text: string): string {
  if (text === '') return text;
  const capital = `${text.charAt(0).toUpperCase()}${text.slice(1)}`;
  return capital.endsWith('.') ? capital : `${capital}.`;
}
