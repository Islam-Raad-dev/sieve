import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../../api/client.js';
import { SessionProvider } from '../../app/SessionContext.jsx';
import EdaPage from './EdaPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

vi.mock('../../components/PlotlyChart.jsx', () => ({
  PlotlyChart: ({ title }) => <div data-testid="plotly-chart">{title}</div>,
}));

const SESSION = '0123456789abcdef0123456789abcdef';

function renderPage(sessionId = SESSION) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={sessionId}>
        <EdaPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('EdaPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('renders conversion rate, cohort metadata, insights, limitations, and charts as plain text', async () => {
    api.getEda.mockResolvedValueOnce({
      session_id: SESSION,
      conversion_rate: 0.275,
      target_distribution: { 0: 130, 1: 50 },
      analyzed_cohort: { rows: 180 },
      insights: ['Known-outcome conversion rate is 27.50%.', '<img src=x onerror=alert(1)>'],
      limitations: ['Aggregates describe the supplied training cohort and do not imply causality.'],
      charts: [
        { id: 'target_distribution', title: 'Target distribution', plotly: { data: [] } },
        { id: 'missingness', title: 'Feature missingness', plotly: { data: [] } },
      ],
    });

    renderPage();

    expect(await screen.findByText('27.5%')).toBeInTheDocument();
    expect(screen.getByText(/Analyzed training cohort: 180 leads/)).toBeInTheDocument();
    expect(screen.getByText(/0: 130 · 1: 50/)).toBeInTheDocument();
    expect(screen.getByText('<img src=x onerror=alert(1)>')).toBeInTheDocument();
    expect(document.querySelector('img')).toBeNull();
    expect(screen.getByText(/do not imply causality/)).toBeInTheDocument();
    expect(screen.getAllByTestId('plotly-chart')).toHaveLength(2);
  });

  it('guides the user to Setup when session configuration is not saved yet', async () => {
    api.getEda.mockRejectedValueOnce(
      new ApiError('VALIDATION_ERROR', 'Save session setup before running data exploration.', 422),
    );
    renderPage();
    expect(await screen.findByText(/Save session setup/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Setup' })).toHaveAttribute('href', '/setup');
  });
});
