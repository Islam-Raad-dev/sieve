import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../../api/client.js';
import { MemoryRouter } from 'react-router';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { ApiError } from '../../api/errors.js';
import EdaPage, { Eda, formatHistoricalConversionRate } from './EdaPage.jsx';

describe('Eda historical conversion rate', () => {
  it('formats an available rate', () => {
    expect(
      formatHistoricalConversionRate({ analysis_status: 'available', conversion_rate: 0.323 }),
    ).toBe('32.3%');
  });

  it('does not render suppressed or unavailable rates as zero', () => {
    expect(
      formatHistoricalConversionRate({ analysis_status: 'suppressed', conversion_rate: null }),
    ).toBe('Not available');
    expect(
      formatHistoricalConversionRate({ analysis_status: 'unavailable', conversion_rate: null }),
    ).toBe('Not available');
  });
});

vi.mock('../../api/client.js', () => ({ api: { getEda: vi.fn(), getSession: vi.fn() } }));

// Component tests verify the released JSON reaches the chart wrapper unchanged;
// Python tests validate real Plotly figures. These tests do not simulate Plotly layout.
vi.mock('../../components/PlotlyChart.jsx', () => ({
  PlotlyChart: ({ figure, title }) => (
    <div data-testid="eda-chart" data-figure={JSON.stringify(figure)}>
      {title}
    </div>
  ),
}));

const SESSION = '0123456789abcdef0123456789abcdef';
const figure = { data: [{ type: 'bar', x: ['Web'], y: [25] }], layout: {} };
const report = {
  session_id: SESSION,
  analysis_status: 'available',
  conversion_rate: 0.25,
  target_distribution: { 0: 75, 1: 25 },
  charts: [{ id: 'released', title: 'Approved aggregate', plotly: figure }],
  insights: ['An association is descriptive, not causal.'],
  limitations: [],
};

beforeEach(() => {
  api.getEda.mockReset();
  api.getSession.mockReset().mockResolvedValue({ session_id: SESSION });
});

describe('EDA API states and release boundary', () => {
  it('shows loading until the real API abstraction resolves', async () => {
    let resolve;
    api.getEda.mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    render(<Eda sessionId={SESSION} />);
    expect(screen.getByRole('status')).toHaveTextContent('Loading');
    resolve(report);
    expect(await screen.findByText('25.0%')).toBeInTheDocument();
    expect(api.getEda).toHaveBeenCalledWith(SESSION);
    expect(screen.getByTestId('eda-chart').dataset.figure).toBe(JSON.stringify(figure));
  });

  it.each(['suppressed', 'unavailable', 'unknown'])(
    'fails closed for %s even if the response contains unexpected aggregates',
    async (status) => {
      api.getEda.mockResolvedValue({
        ...report,
        analysis_status: status,
        limitations: ['An approved disclosure policy is required.'],
        insights: ['SECRET_STATISTIC'],
        charts: [{ ...report.charts[0], title: 'SECRET_CATEGORY' }],
      });
      render(<Eda sessionId={SESSION} />);
      expect(await screen.findByText('Not available')).toBeInTheDocument();
      expect(screen.getByText('An approved disclosure policy is required.')).toBeInTheDocument();
      expect(screen.queryByText('25.0%')).not.toBeInTheDocument();
      expect(screen.queryByText('SECRET_STATISTIC')).not.toBeInTheDocument();
      expect(screen.queryByText('SECRET_CATEGORY')).not.toBeInTheDocument();
      expect(screen.queryByTestId('eda-chart')).not.toBeInTheDocument();
    },
  );

  it('renders an available zero rate honestly and handles an empty chart list', async () => {
    api.getEda.mockResolvedValue({ ...report, conversion_rate: 0, insights: [], charts: [] });
    render(<Eda sessionId={SESSION} />);
    expect(await screen.findByText('0.0%')).toBeInTheDocument();
    expect(screen.getByText('No charts are available for this analysis.')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'What stands out' })).not.toBeInTheDocument();
  });

  it('handles an empty response', async () => {
    api.getEda.mockResolvedValue(null);
    render(<Eda sessionId={SESSION} />);
    expect(await screen.findByText('Nothing to show yet.')).toBeInTheDocument();
  });

  it('shows backend validation errors and supports retry without fabricating charts', async () => {
    api.getEda
      .mockRejectedValueOnce(new ApiError('VALIDATION_ERROR', 'Train the models first.', 422))
      .mockResolvedValueOnce(report);
    const user = userEvent.setup();
    render(<Eda sessionId={SESSION} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Train the models first.');
    expect(screen.queryByTestId('eda-chart')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('25.0%')).toBeInTheDocument();
    expect(api.getEda).toHaveBeenCalledTimes(2);
  });

  it('renders untrusted narrative strings as text, not executable markup', async () => {
    const text = '<img src=x onerror="window.PII_LEAK=true">';
    api.getEda.mockResolvedValue({ ...report, insights: [text] });
    const { container } = render(<Eda sessionId={SESSION} />);
    expect(await screen.findByText(text)).toBeInTheDocument();
    expect(container.querySelector('img')).toBeNull();
  });

  it('discards a stale result when the session changes', async () => {
    let resolveOld;
    api.getEda
      .mockReturnValueOnce(
        new Promise((done) => {
          resolveOld = done;
        }),
      )
      .mockResolvedValueOnce({ ...report, conversion_rate: 0.5 });
    const { rerender } = render(<Eda sessionId={SESSION} />);
    rerender(<Eda sessionId={'f'.repeat(32)} />);
    expect(await screen.findByText('50.0%')).toBeInTheDocument();
    await act(async () => resolveOld({ ...report, conversion_rate: 0.1 }));
    await waitFor(() => expect(screen.queryByText('10.0%')).not.toBeInTheDocument());
    expect(screen.getByText('50.0%')).toBeInTheDocument();
  });
});

const reference = { session_id: SESSION, revision: 3, identity_sha256: 'a'.repeat(64) };
function cohortClient() {
  return {
    getStatus: vi.fn().mockResolvedValue({ ...reference, status: 'ready' }),
    prepare: vi.fn(),
    getJob: vi.fn(),
    getAnalysis: vi.fn().mockResolvedValue({ reference, report }),
  };
}
function renderPage(client) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={SESSION}>
        <EdaPage cohortClient={client} />
      </SessionProvider>
    </MemoryRouter>,
  );
}

it('keeps the actual production route on its existing API when no provisional client is injected', async () => {
  api.getEda.mockResolvedValue(report);
  renderPage(undefined);
  expect(await screen.findByText('25.0%')).toBeInTheDocument();
  expect(api.getEda).toHaveBeenCalledExactlyOnceWith(SESSION);
  expect(screen.queryByRole('button', { name: 'Prepare training cohort' })).not.toBeInTheDocument();
});

it('renders matching analysis only after a service supplies a complete ready reference', async () => {
  const client = cohortClient();
  renderPage(client);
  expect(await screen.findByText('25.0%')).toBeInTheDocument();
  expect(client.getAnalysis).toHaveBeenCalledExactlyOnceWith(SESSION, reference);
  expect(client.prepare).not.toHaveBeenCalled();
  expect(api.getEda).not.toHaveBeenCalled();
});

it('withholds analysis entirely until preparation is explicit', async () => {
  const client = cohortClient();
  client.getStatus.mockRejectedValue({ code: 'COHORT_NOT_READY' });
  renderPage(client);
  expect(
    await screen.findByRole('button', { name: 'Prepare training cohort' }),
  ).toBeInTheDocument();
  expect(client.getAnalysis).not.toHaveBeenCalled();
  expect(client.prepare).not.toHaveBeenCalled();
});

it.each([
  { ...reference, revision: 4 },
  { ...reference, identity_sha256: 'b'.repeat(64) },
  { ...reference, session_id: 'f'.repeat(32) },
  null,
])(
  'rejects missing or mismatched analysis provenance before rendering aggregates',
  async (actual) => {
    const client = cohortClient();
    client.getAnalysis.mockResolvedValue({ reference: actual, report });
    renderPage(client);
    expect(await screen.findByRole('alert')).toHaveTextContent('does not match');
    expect(screen.queryByTestId('eda-chart')).not.toBeInTheDocument();
    expect(screen.queryByText('25.0%')).not.toBeInTheDocument();
  },
);

it('discards an old analysis after the ready cohort revision changes', async () => {
  const client = cohortClient();
  let resolveOld;
  const next = { ...reference, revision: 4, identity_sha256: 'b'.repeat(64) };
  client.getStatus
    .mockResolvedValueOnce({ ...reference, status: 'ready' })
    .mockResolvedValueOnce({ ...next, status: 'ready' });
  client.getAnalysis
    .mockReturnValueOnce(
      new Promise((done) => {
        resolveOld = done;
      }),
    )
    .mockResolvedValueOnce({ reference: next, report: { ...report, conversion_rate: 0.5 } });
  renderPage(client);
  await userEvent.click(await screen.findByRole('button', { name: 'Refresh cohort status' }));
  expect(await screen.findByText('50.0%')).toBeInTheDocument();
  await act(async () => resolveOld({ reference, report: { ...report, conversion_rate: 0.1 } }));
  expect(screen.queryByText('10.0%')).not.toBeInTheDocument();
});
