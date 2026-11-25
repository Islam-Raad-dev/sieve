import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { ApiStates, ErrorState } from './StateViews.jsx';

describe('ErrorState', () => {
  it('shows a "coming soon" state for not-implemented features', () => {
    render(<ErrorState error={{ code: 'NOT_IMPLEMENTED', message: 'Not yet (T-012).' }} />);
    expect(screen.getByText('Coming soon')).toBeInTheDocument();
    expect(screen.getByText('Not yet (T-012).')).toBeInTheDocument();
  });

  it('offers a retry for real errors', () => {
    render(<ErrorState error={{ code: 'NETWORK_ERROR', message: 'Down.' }} onRetry={() => {}} />);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });
});

describe('ApiStates', () => {
  it('renders loading, empty, and data states', () => {
    const { rerender } = render(
      <ApiStates result={{ loading: true, data: null, error: null }}>{() => 'data'}</ApiStates>,
    );
    expect(screen.getByRole('status')).toHaveTextContent('Loading');
    rerender(
      <ApiStates result={{ loading: false, data: null, error: null }} emptyTitle="Empty!">
        {() => 'data'}
      </ApiStates>,
    );
    expect(screen.getByText('Empty!')).toBeInTheDocument();
    rerender(
      <ApiStates result={{ loading: false, data: { x: 1 }, error: null }}>
        {(d) => `x=${d.x}`}
      </ApiStates>,
    );
    expect(screen.getByText('x=1')).toBeInTheDocument();
  });
});
