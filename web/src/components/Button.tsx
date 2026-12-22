import type { ButtonHTMLAttributes } from 'react';
import { Link } from 'react-router-dom';

export type ButtonVariant = 'primary' | 'secondary' | 'tertiary';

// Every variant has a 1px border at all times (transparent or colored): hover and focus
// change colors only, never the geometry.
const VARIANT: Record<ButtonVariant, string> = {
  primary: 'bg-ink text-surface border-ink hover:bg-secondary hover:border-secondary',
  secondary: 'bg-surface text-ink border-ink hover:bg-page',
  tertiary: 'bg-surface text-ink border-line hover:border-muted',
};

const BASE =
  'inline-flex h-10 shrink-0 items-center justify-center whitespace-nowrap rounded-control border px-4 text-body font-semibold transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50';

export function buttonClass(variant: ButtonVariant): string {
  return `${BASE} ${VARIANT[variant]}`;
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant: ButtonVariant;
}

export function Button({ variant, className = '', type = 'button', ...rest }: ButtonProps) {
  return <button type={type} className={`${buttonClass(variant)} ${className}`} {...rest} />;
}

export function ButtonLink({ variant, to, children }: { variant: ButtonVariant; to: string; children: string }) {
  return (
    <Link to={to} className={buttonClass(variant)}>
      {children}
    </Link>
  );
}

/** Small pill action inside table rows ("Сделать эталоном"). */
export function RowButton(props: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      className="inline-flex h-7 items-center rounded-pill border border-line bg-surface px-3 text-label font-semibold text-secondary transition-colors duration-150 hover:border-ink hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
      {...props}
    />
  );
}
