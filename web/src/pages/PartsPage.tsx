import { useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ApiError } from '../api/client';
import { useCreatePart, usePartsOverview } from '../api/queries';
import type { PartRow } from '../api/types';
import { VerdictBadge } from '../components/Badge';
import { Button } from '../components/Button';
import { ErrorCard, explain } from '../components/ErrorCard';
import { PageHeader } from '../components/Layout';
import { Modal } from '../components/Modal';
import { Cell, EmptyRow, Row, SkeletonRows, Table, type Column } from '../components/Table';
import { fmtDate, fmtDateTime } from '../lib/format';

const COLUMNS: Column[] = [
  { header: 'ID детали', width: '13%' },
  { header: 'Описание', width: '33%' },
  { header: 'Последний скан', width: '16%' },
  { header: 'Дефекты', width: '10%' },
  { header: 'Эталон', width: '11%' },
  { header: 'Вердикт', width: '17%' },
];

const INPUT =
  'h-10 rounded-control border border-line bg-surface px-3 text-body text-ink outline-none transition-colors duration-150 placeholder:text-muted focus:border-ink';

function VerdictCell({ row }: { row: PartRow }) {
  if (row.verdict) return <VerdictBadge verdict={row.verdict} />;
  const text = row.comparison_issue === 'no_scans' ? 'нет сканов' : row.comparison_issue === 'grid_mismatch' ? 'сетки не совпали' : 'нет эталона';
  return <span className="text-caption">{text}</span>;
}

function NewPartModal({ onClose }: { onClose: () => void }) {
  const [partId, setPartId] = useState('');
  const [description, setDescription] = useState('');
  const create = useCreatePart();
  const navigate = useNavigate();

  const submit = (event: FormEvent) => {
    event.preventDefault();
    create.mutate(
      { part_id: partId.trim(), description: description.trim(), created_at: new Date().toISOString() },
      { onSuccess: (part) => navigate(`/parts/${encodeURIComponent(part.part_id)}`) },
    );
  };
  const error = create.error;
  const message = error
    ? error instanceof ApiError && error.code === 'validation_error'
      ? 'Укажите ID детали.'
      : `${explain(error).title}: ${explain(error).text}`
    : '';

  return (
    <Modal title="Новая деталь" onClose={onClose}>
      <form onSubmit={submit} className="flex flex-col gap-3">
        <label className="flex flex-col gap-1 text-note text-secondary">
          ID детали
          <input className={INPUT} value={partId} onChange={(e) => setPartId(e.target.value)} placeholder="WS-0147" autoFocus />
        </label>
        <label className="flex flex-col gap-1 text-note text-secondary">
          Описание
          <input className={INPUT} value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Лонжерон крыла, левый" />
        </label>
        <p className="h-9 text-note text-secondary" role="status">
          {message}
        </p>
        <div className="flex justify-end gap-3">
          <Button variant="tertiary" onClick={onClose}>
            Отмена
          </Button>
          <Button variant="primary" type="submit" disabled={create.isPending || partId.trim() === ''}>
            Создать
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export function PartsPage() {
  const overview = usePartsOverview();
  const [query, setQuery] = useState('');
  const [creating, setCreating] = useState(false);
  const needle = query.trim().toLowerCase();
  const rows = (overview.data ?? []).filter(
    (row) => needle === '' || row.part.part_id.toLowerCase().includes(needle) || row.part.description.toLowerCase().includes(needle),
  );

  return (
    <>
      <PageHeader
        title="Детали"
        actions={
          <>
            <input
              className={`${INPUT} w-[320px]`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Поиск по ID или описанию"
              aria-label="Поиск по ID или описанию"
            />
            <Button variant="primary" onClick={() => setCreating(true)}>
              Новая деталь
            </Button>
          </>
        }
      />
      {overview.error ? (
        <ErrorCard error={overview.error} />
      ) : (
        <Table columns={COLUMNS}>
          {overview.data === undefined ? (
            <SkeletonRows columns={COLUMNS.length} />
          ) : rows.length === 0 ? (
            <EmptyRow columns={COLUMNS.length} text={needle ? 'Ничего не найдено по этому запросу.' : 'Деталей пока нет, создайте первую.'} />
          ) : (
            rows.map((row) => (
              <Row key={row.part.part_id}>
                <Cell className="font-semibold">
                  <Link to={`/parts/${encodeURIComponent(row.part.part_id)}`} className="hover:underline">
                    {row.part.part_id}
                  </Link>
                </Cell>
                <Cell className="text-secondary">{row.part.description}</Cell>
                <Cell>{row.last_scan_at ? fmtDateTime(row.last_scan_at) : <span className="text-caption">нет сканов</span>}</Cell>
                <Cell>{row.last_defect_count ?? ''}</Cell>
                <Cell className="text-caption">{row.baseline_scanned_at ? fmtDate(row.baseline_scanned_at) : 'не выбран'}</Cell>
                <Cell>
                  <VerdictCell row={row} />
                </Cell>
              </Row>
            ))
          )}
        </Table>
      )}
      <p className="mt-3 text-note text-caption">Вердикт берётся из последнего сравнения с эталоном детали.</p>
      {creating && <NewPartModal onClose={() => setCreating(false)} />}
    </>
  );
}
