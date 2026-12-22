import { ButtonLink } from '../components/Button';
import { Card } from '../components/Card';
import { PageHeader } from '../components/Layout';

export function NotFoundPage() {
  return (
    <>
      <PageHeader title="Страница не найдена" />
      <Card className="flex items-center justify-between">
        <p className="text-body text-secondary">Такого экрана в интерфейсе нет.</p>
        <ButtonLink variant="secondary" to="/">
          К деталям
        </ButtonLink>
      </Card>
    </>
  );
}
