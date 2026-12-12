import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api as mockApi } from '../../api/client.js';
import ExportPage from './ExportPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

function renderPage(initialSessionId = '0123456789abcdef0123456789abcdef') {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={initialSessionId}>
        <ExportPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('ExportPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('shows the report summary, limitations, and overrides', async () => {
    renderPage();

    expect(await screen.findByText(/ranked leads best on validation data/)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Limitations' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Your overrides' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Download report' })).toBeEnabled();
  });

  it('shows model comparison, global explanation, and latest scoring summary when included in the report', async () => {
    mockApi.exportReport.mockResolvedValueOnce({
      session_id: '0123456789abcdef0123456789abcdef',
      generated_at: '2026-12-12T00:00:00Z',
      summary: 'Local report with SHAP and scoring.',
      dataset: { rows: 1200, columns: 9 },
      quality_findings: [],
      user_overrides: [],
      model_comparison: {
        session_id: '0123456789abcdef0123456789abcdef',
        primary_metric: 'pr_auc',
        k: 30,
        selected_model: 'random_forest',
        selection_basis: 'validation',
        baselines: [],
        models: [
          {
            model_name: 'random_forest',
            status: 'ok',
            calibrated: true,
            calibration: { chosen_method: 'platt' },
            test_metrics: { pr_auc: 0.612, brier: 0.141 },
            limitations: [],
          },
        ],
      },
      global_explanation: {
        session_id: '0123456789abcdef0123456789abcdef',
        model_name: 'random_forest',
        method: 'shap',
        features: [{ feature: 'pages_visited', mean_abs_contribution: 0.42 }],
        disclaimer: 'These numbers describe how the model uses each feature.',
      },
      scoring_summary: {
        model_name: 'random_forest',
        model_version: 'run_rf (v1.0)',
        score_kind: 'calibrated_probability',
        scored_count: 25,
        warning_count: 1,
        top_score: 0.88,
        scored_at: '2026-12-12T00:01:00Z',
      },
      limitations: ['Explanations describe model behavior, not causal effects.'],
    });
    renderPage();
    expect(
      await screen.findByRole('heading', { name: 'Model comparison & calibration' }),
    ).toBeInTheDocument();
    expect(screen.getByText(/Calibrated \(platt\)/)).toBeInTheDocument();
    expect(screen.getByText(/Top model features \(shap\)/)).toBeInTheDocument();
    expect(screen.getByText(/pages_visited: 0\.420/)).toBeInTheDocument();
    expect(screen.getByText(/Scored/)).toHaveTextContent('Scored 25 leads using random_forest');
  });

  it('asks for a dataset when no session is loaded', () => {
    renderPage(null);

    expect(screen.getByText(/Upload a CSV of historical leads/)).toBeInTheDocument();
    expect(mockApi.exportReport).not.toHaveBeenCalled();
  });
});
