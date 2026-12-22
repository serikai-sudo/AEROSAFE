import { ApiError } from '../api/client';
import { ButtonLink } from './Button';
import { Card } from './Card';

interface Explanation {
  title: string;
  text: string;
}

const EXPLAIN: Record<string, Explanation> = {
  not_found: { title: 'Не найдено', text: 'Такой детали, скана или задачи нет в истории.' },
  part_not_found: { title: 'Деталь не найдена', text: 'Такой детали нет в истории.' },
  baseline_missing: {
    title: 'Оператор не выбрал эталон',
    text: 'Выберите эталон в истории сканов детали, тогда сравнение станет доступно.',
  },
  grid_mismatch: {
    title: 'Срезы сняты на разных сетках',
    text: 'Эти сканы нельзя совместить, сравнивайте сканы с одинаковой сеткой изображения.',
  },
  scan_not_in_part: { title: 'Скан относится к другой детали', text: 'Чужие детали в сравнение не попадают.' },
  calibration_missing: {
    title: 'Калибровка не выполнена',
    text: 'Сначала откалибруйте прибор по двум пластинам на экране калибровки.',
  },
  validation_error: { title: 'Данные не прошли проверку', text: 'Сервер отклонил запрос, ниже его пояснение.' },
  part_exists: { title: 'Деталь уже есть', text: 'Деталь с таким ID уже зарегистрирована.' },
  network: { title: 'Сервер не отвечает', text: 'Проверьте, что бэкенд AEROSAFE запущен.' },
};

export function explain(error: Error): Explanation {
  if (error instanceof ApiError) {
    return EXPLAIN[error.code] ?? { title: 'Ошибка сервера', text: 'Сервер не смог выполнить запрос.' };
  }
  return { title: 'Ошибка интерфейса', text: 'Обновите страницу и повторите действие.' };
}

export function ErrorCard({ error, action }: { error: Error; action?: { to: string; label: string } }) {
  const { title, text } = explain(error);
  const code = error instanceof ApiError ? error.code : 'client';
  return (
    <Card className="flex min-h-[132px] items-center justify-between gap-6">
      <div className="min-w-0">
        <h2 className="text-section">{title}</h2>
        <p className="mt-1 text-body text-secondary">{text}</p>
        <p className="mt-2 truncate text-label text-caption" title={error.message}>
          Код ответа: {code}. {error.message}
        </p>
      </div>
      {action && <ButtonLink variant="secondary" to={action.to}>{action.label}</ButtonLink>}
    </Card>
  );
}
