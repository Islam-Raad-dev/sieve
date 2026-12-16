import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';
import { SessionProvider } from './SessionContext.jsx';

const MOCK_SESSION_ID = '0123456789abcdef0123456789abcdef';

vi.mock('../api/client.js', async (importOriginal) => {
  const { ApiError } = await importOriginal();
  const { makeMockApi } = await import('../test/mockApi.js');
  return { ApiError, api: makeMockApi(), streamChat: vi.fn(), USE_MOCKS: true };
});
// Plotly does not run in jsdom; charts are covered by manual checks.
vi.mock('../components/PlotlyChart.jsx', () => ({ PlotlyChart: () => null }));

const PAGES = [
  ['/', 'Sieve dashboard', null],
  ['/upload', 'Upload historical leads', 'Rows'],
  ['/setup', 'Set up the prediction', 'Save setup'],
  ['/quality', 'Data quality check', 'Placeholder values'],
  ['/explore', 'Explore conversion patterns', /historical leads converted/],
  ['/models', 'Compare models', 'baseline: random_ranking'],
  ['/explain', 'Understand the model', /do not show cause and effect/],
  ['/score', 'Rank new leads', 'Upload new leads to rank them.'],
  ['/export', 'Export your report', 'Download report'],
];

function renderAt(path) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <SessionProvider initialSessionId={MOCK_SESSION_ID}>
        <App />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('App in mock mode', () => {
  it.each(PAGES)('renders %s', async (path, heading, content) => {
    renderAt(path);
    expect(await screen.findByRole('heading', { level: 1, name: heading })).toBeInTheDocument();
    if (content) expect((await screen.findAllByText(content)).length).toBeGreaterThan(0);
    expect(screen.getByText('Mock data')).toBeInTheDocument();
  });

  it('keeps the workflow navigation accessible with named steps', () => {
    renderAt('/');
    const navigation = screen.getByRole('navigation', { name: 'Workflow' });
    expect(navigation).toHaveTextContent('Your workflow');
    expect(navigation).toHaveTextContent('Dashboard');
    expect(screen.getByRole('link', { name: '1. Upload' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: '8. Export' })).toBeInTheDocument();
  });

  it('shows an empty state when no dataset is loaded', async () => {
    render(
      <MemoryRouter initialEntries={['/quality']}>
        <SessionProvider initialSessionId={null}>
          <App />
        </SessionProvider>
      </MemoryRouter>,
    );
    expect(await screen.findByText('No dataset yet')).toBeInTheDocument();
  });
});
