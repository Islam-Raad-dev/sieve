import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../../api/client.js';
import { SessionProvider } from '../../app/SessionContext.jsx';
import ExplainPage from './ExplainPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

vi.mock('../../components/PlotlyChart.jsx', () => ({
  PlotlyChart: ({ title }) => <div data-testid="explain-plotly-chart">{title}</div>,
}));

const SESSION = '0123456789abcdef0123456789abcdef';

function renderPage(sessionId = SESSION) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={sessionId}>
        <ExplainPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('ExplainPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('shows global importance, causal disclaimer, plot when present, and local lead explanation', async () => {
    api.explainGlobal.mockResolvedValueOnce({
      session_id: SESSION,
      model_name: 'xgboost',
      method: 'shap',
      features: [
        { feature: 'emails_opened', mean_abs_contribution: 0.42 },
        { feature: 'pages_visited', mean_abs_contribution: 0.31 },
      ],
      plot: { data: [{ type: 'bar', x: [0.31, 0.42], y: ['pages_visited', 'emails_opened'] }] },
      disclaimer:
        'These numbers describe how the model uses each feature. They do not show cause and effect.',
    });

    renderPage();

    expect(await screen.findByText('emails_opened')).toBeInTheDocument();
    expect(screen.getByTestId('explain-plotly-chart')).toHaveTextContent(
      'Global feature influence (xgboost, shap)',
    );
    expect(screen.getByText(/do not show cause and effect/)).toBeInTheDocument();

    const input = screen.getByLabelText('Validation row index');
    await userEvent.clear(input);
    await userEvent.type(input, '2');
    await userEvent.click(screen.getByRole('button', { name: 'Explain lead' }));

    expect(api.explainLocal).toHaveBeenCalledWith(SESSION, 2);
    expect(await screen.findByText(/Top feature contributions for row 0/)).toBeInTheDocument();
    expect(screen.getByText('+0.2500')).toBeInTheDocument();
    expect(screen.getByText('-0.0600')).toBeInTheDocument();
  });

  it('renders untrusted feature values as plain text and displays local backend errors', async () => {
    const xss = '<script>window.evil=1</script>';
    api.explainLocal.mockResolvedValueOnce({
      session_id: SESSION,
      model_name: 'logistic_regression',
      row_index: 0,
      score: 0.72,
      base_value: 0.1,
      contributions: [{ feature: 'lead_source', value: xss, contribution: 0.12 }],
      disclaimer: 'Model behavior only.',
    });

    const { container } = renderPage();
    await screen.findByText('emails_opened');
    await userEvent.click(screen.getByRole('button', { name: 'Explain lead' }));
    expect(await screen.findByText(xss)).toBeInTheDocument();
    expect(container.querySelector('script')).toBeNull();

    api.explainLocal.mockRejectedValueOnce(
      new ApiError('VALIDATION_ERROR', 'The row_index is outside the validation set.', 422),
    );
    await userEvent.click(screen.getByRole('button', { name: 'Explain lead' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('outside the validation set');
  });
});
