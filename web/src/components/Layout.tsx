import type { ReactNode } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';

function TopBar() {
  const { pathname } = useLocation();
  const onCalibration = pathname.startsWith('/calibration');
  const link = (active: boolean) =>
    `text-body font-semibold transition-colors duration-150 ${active ? 'text-surface' : 'text-muted hover:text-surface'}`;
  return (
    <header className="h-16 bg-ink">
      <div className="flex h-full items-center justify-between px-10">
        <nav className="flex items-center gap-6">
          <Link to="/" className="mr-4 text-body font-bold tracking-brand text-surface">
            AEROSAFE
          </Link>
          <NavLink to="/" className={() => link(!onCalibration)}>
            Детали
          </NavLink>
          <NavLink to="/calibration" className={() => link(onCalibration)}>
            Калибровка
          </NavLink>
        </nav>
        <span className="text-note text-muted">Имитация прибора</span>
      </div>
    </header>
  );
}

export function Layout() {
  return (
    <div className="min-h-screen">
      <TopBar />
      <main className="mx-auto w-full max-w-[1040px] px-6 pb-16 pt-8">
        <Outlet />
      </main>
    </div>
  );
}

export interface Crumb {
  label: string;
  to?: string;
}

export function PageHeader({
  crumbs,
  title,
  badge,
  actions,
  subtitle,
}: {
  crumbs?: Crumb[];
  title: string;
  badge?: ReactNode;
  actions?: ReactNode;
  subtitle?: ReactNode;
}) {
  return (
    <div className="mb-6">
      {crumbs && (
        <p className="mb-2 h-[18px] truncate text-note text-caption">
          {crumbs.map((crumb, index) => (
            <span key={`${crumb.label}-${index}`}>
              {index > 0 && ' / '}
              {crumb.to ? (
                <Link to={crumb.to} className="hover:text-ink">
                  {crumb.label}
                </Link>
              ) : (
                crumb.label
              )}
            </span>
          ))}
        </p>
      )}
      <div className="flex min-h-10 items-center justify-between gap-4">
        <div className="flex min-w-0 items-center gap-3">
          <h1 className="truncate text-title">{title}</h1>
          {badge}
        </div>
        {actions && <div className="flex shrink-0 items-center gap-3">{actions}</div>}
      </div>
      {subtitle !== undefined && <p className="mt-2 h-5 truncate text-body text-secondary">{subtitle}</p>}
    </div>
  );
}
