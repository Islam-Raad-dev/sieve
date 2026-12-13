import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../../api/client.js';
import { SessionProvider } from '../../app/SessionContext.jsx';
import ModelsPage from './ModelsPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

vi.mock('../../components/PlotlyChart.jsx', () => ({
  PlotlyChart: ({ figure, title }) => (
    <div data-testid="calibration-plotly-chart" data-traces={figure?.data?.length ?? 0}>
      {title || figure?.layout?.title?.text || 'Calibration chart'}
    </div>
  ),
}));

const SESSION = '0123456789abcdef0123456789abcdef';

function renderPage(sessionId = SESSION) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={sessionId}>
        <ModelsPage pollIntervalMs={10} />
      </SessionProvider>
    </MemoryRouter>,
  );
}

const comparisonWithTest = {
  session_id: SESSION,
  primary_metric: 'pr_auc',
  k: 20,
  selected_model: 'xgboost',
  selection_basis: 'validation_selection',
  models: [
    {
      model_name: 'logistic_regression',
      status: 'ok',
      reason: null,
      validation_metrics: {
        precision: 0.52,
        recall: 0.61,
        f1: 0.56,
        roc_auc: 0.74,
        pr_auc: 0.55,
        precision_at_k: 0.6,
        brier: 0.19,
        log_loss: 0.54,
      },
      test_metrics: null,
      training_time_s: 0.12,
      inference_time_s: 0.01,
      calibrated: false,
      calibration: {
        selected_method: 'uncalibrated',
        score_type: 'relative',
        calibration_set_size: 30,
        selection_set_size: 30,
        isotonic_min_rows: 1000,
        n_bins: 10,
        brier: 0.19,
        log_loss: 0.54,
        candidates: [
          {
            method: 'uncalibrated',
            status: 'evaluated',
            reason: null,
            brier: 0.19,
            log_loss: 0.54,
            selected: true,
            curve: [],
          },
          {
            method: 'platt',
            status: 'evaluated',
            reason: null,
            brier: 0.21,
            log_loss: 0.58,
            selected: false,
            curve: [],
          },
          {
            method: 'isotonic',
            status: 'skipped',
            reason:
              'Calibration set has 30 rows; isotonic calibration requires at least 1000 rows.',
            brier: null,
            log_loss: null,
            selected: false,
            curve: [],
          },
        ],
        curve: [],
        plot: {
          data: [
            { type: 'scatter', name: 'Perfect calibration', x: [0, 1], y: [0, 1] },
            { type: 'scatter', name: 'Uncalibrated', x: [0.2, 0.7], y: [0.22, 0.68] },
          ],
          layout: { title: { text: 'logistic_regression: Calibration curve (selection split)' } },
        },
        warnings: [
          'Calibration set has 30 rows (fewer than 1000); isotonic calibration was skipped and only Platt scaling was evaluated.',
        ],
      },
      limitations: [
        'Calibration did not improve Brier score on the selection set; scores remain relative rankings, not calibrated conversion probabilities.',
      ],
    },
    {
      model_name: 'xgboost',
      status: 'ok',
      reason: null,
      validation_metrics: {
        precision: 0.58,
        recall: 0.63,
        f1: 0.6,
        roc_auc: 0.79,
        pr_auc: 0.62,
        precision_at_k: 0.7,
        brier: 0.15,
        log_loss: 0.46,
      },
      test_metrics: {
        precision: 0.54,
        recall: 0.6,
        f1: 0.57,
        roc_auc: 0.77,
        pr_auc: 0.59,
        precision_at_k: 0.65,
        brier: 0.16,
        log_loss: 0.48,
      },
      training_time_s: 0.45,
      inference_time_s: 0.02,
      calibrated: true,
      calibration: {
        selected_method: 'platt',
        score_type: 'calibrated',
        calibration_set_size: 30,
        selection_set_size: 30,
        isotonic_min_rows: 1000,
        n_bins: 10,
        brier: 0.15,
        log_loss: 0.46,
        candidates: [
          {
            method: 'uncalibrated',
            status: 'evaluated',
            reason: null,
            brier: 0.18,
            log_loss: 0.52,
            selected: false,
            curve: [],
          },
          {
            method: 'platt',
            status: 'evaluated',
            reason: null,
            brier: 0.15,
            log_loss: 0.46,
            selected: true,
            curve: [],
          },
          {
            method: 'isotonic',
            status: 'skipped',
            reason:
              'Calibration set has 30 rows; isotonic calibration requires at least 1000 rows.',
            brier: null,
            log_loss: null,
            selected: false,
            curve: [],
          },
        ],
        curve: [],
        plot: {
          data: [
            { type: 'scatter', name: 'Perfect calibration', x: [0, 1], y: [0, 1] },
            { type: 'scatter', name: 'Uncalibrated', x: [0.2, 0.8], y: [0.3, 0.7] },
            { type: 'scatter', name: 'Selected: platt', x: [0.28, 0.72], y: [0.3, 0.7] },
          ],
          layout: { title: { text: 'xgboost: Calibration curve (selection split)' } },
        },
        warnings: [
          'Calibration set has 30 rows (fewer than 1000); isotonic calibration was skipped and only Platt scaling was evaluated.',
        ],
      },
      limitations: [],
    },
    {
      model_name: 'tabpfn',
      status: 'skipped',
      reason: 'TabPFN is not installed (optional).',
      validation_metrics: null,
      test_metrics: null,
      training_time_s: null,
      inference_time_s: null,
      calibrated: false,
      calibration: null,
      limitations: [],
    },
  ],
  baselines: [
    {
      name: 'random_ranking',
      validation_metrics: {
        precision: 0.3,
        recall: 0.5,
        f1: 0.37,
        roc_auc: 0.5,
        pr_auc: 0.31,
        precision_at_k: 0.3,
        brier: 0.33,
        log_loss: 1.01,
      },
      test_metrics: {
        precision: 0.29,
        recall: 0.48,
        f1: 0.36,
        roc_auc: 0.49,
        pr_auc: 0.3,
        precision_at_k: 0.28,
        brier: 0.34,
        log_loss: 1.04,
      },
    },
    {
      name: 'prior_rate',
      validation_metrics: {
        precision: 0.0,
        recall: 0.0,
        f1: 0.0,
        roc_auc: 0.5,
        pr_auc: 0.32,
        precision_at_k: 0.32,
        brier: 0.22,
        log_loss: 0.63,
      },
      test_metrics: {
        precision: 0.0,
        recall: 0.0,
        f1: 0.0,
        roc_auc: 0.5,
        pr_auc: 0.31,
        precision_at_k: 0.31,
        brier: 0.21,
        log_loss: 0.61,
      },
    },
  ],
};

describe('ModelsPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('always displays candidate models, both baselines, score types, and holdout test panel', async () => {
    api.getModels.mockResolvedValueOnce(comparisonWithTest);
    renderPage();

    expect((await screen.findAllByText('Precision@20')).length).toBe(2);
    expect(screen.getAllByText('baseline: random_ranking').length).toBeGreaterThan(0);
    expect(screen.getAllByText('baseline: prior_rate').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Relative ranking/).length).toBeGreaterThan(0);
    expect(screen.getByText('TabPFN is not installed (optional).')).toBeInTheDocument();
    expect(screen.getByText('Holdout test evaluation (touched once)')).toBeInTheDocument();
    expect(screen.getByText('0.45s')).toBeInTheDocument();
  });

  it('shows a clear empty state before any training run exists', async () => {
    api.getModels.mockRejectedValueOnce(
      new ApiError('NO_TRAINED_MODELS', 'No models have been trained for this session yet.', 404),
    );
    renderPage();

    expect(await screen.findByText('No models trained yet')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Step 2' })).toHaveAttribute('href', '/setup');
  });

  it('shows a backend error when loading comparison fails unexpectedly', async () => {
    api.getModels.mockRejectedValueOnce(
      new ApiError('SESSION_CORRUPTED', 'The session data is damaged.', 409),
    );
    renderPage();

    expect(await screen.findByText('The session data is damaged.')).toBeInTheDocument();
  });

  it('starts a training job, polls until SUCCEEDED, and reloads comparison', async () => {
    api.getModels
      .mockRejectedValueOnce(
        new ApiError('NO_TRAINED_MODELS', 'No models have been trained for this session yet.', 404),
      )
      .mockResolvedValueOnce(comparisonWithTest);
    api.train.mockResolvedValueOnce({
      job_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      session_id: SESSION,
      kind: 'train',
      status: 'QUEUED',
      progress: 0.0,
      message: '',
    });
    api.getJob
      .mockResolvedValueOnce({
        job_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        session_id: SESSION,
        kind: 'train',
        status: 'RUNNING',
        progress: 0.3,
        message: 'Training logistic_regression',
      })
      .mockResolvedValueOnce({
        job_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        session_id: SESSION,
        kind: 'train',
        status: 'RUNNING',
        progress: 0.7,
        message: 'Training xgboost',
      })
      .mockResolvedValueOnce({
        job_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        session_id: SESSION,
        kind: 'train',
        status: 'SUCCEEDED',
        progress: 1.0,
        message: 'Done',
      });

    renderPage();
    expect(await screen.findByText('No models trained yet')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Train models' }));

    expect(api.train).toHaveBeenCalledWith(SESSION, {
      models: ['logistic_regression', 'random_forest', 'xgboost', 'tabpfn'],
    });
    await waitFor(() => {
      expect(api.getModels).toHaveBeenCalledTimes(2);
    });
    expect(await screen.findByText('Holdout test evaluation (touched once)')).toBeInTheDocument();
  });

  it('reports failed or interrupted training jobs safely', async () => {
    api.getModels.mockResolvedValueOnce(comparisonWithTest);
    api.train.mockResolvedValueOnce({
      job_id: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
      session_id: SESSION,
      kind: 'train',
      status: 'INTERRUPTED',
      progress: 0.4,
      message: 'Interrupted by a backend restart. Start it again.',
      error: null,
    });

    renderPage();
    await screen.findByText('Holdout test evaluation (touched once)');

    await userEvent.click(screen.getByRole('button', { name: 'Train models' }));
    expect(
      await screen.findByText('Interrupted by a backend restart. Start it again.'),
    ).toBeInTheDocument();
  });

  it('renders backend limitation strings as plain text', async () => {
    const xssPayload = '<img src=x onerror=alert(1)>';
    const custom = structuredClone(comparisonWithTest);
    custom.models[0].limitations = [xssPayload];
    api.getModels.mockResolvedValueOnce(custom);

    const { container } = renderPage();
    expect(await screen.findByText(xssPayload)).toBeInTheDocument();
    expect(container.querySelector('img')).toBeNull();
  });

  it('stops polling and re-enables training when polling fails', async () => {
    api.getModels.mockResolvedValueOnce(comparisonWithTest);
    api.train.mockResolvedValueOnce({
      job_id: 'cccccccccccccccccccccccccccccccc',
      session_id: SESSION,
      kind: 'train',
      status: 'QUEUED',
      progress: 0.0,
      message: '',
    });
    api.getJob.mockRejectedValueOnce(
      new ApiError('NETWORK_ERROR', 'Cannot reach the Sieve backend.', 0),
    );

    renderPage();
    await screen.findByText('Holdout test evaluation (touched once)');

    await userEvent.click(screen.getByRole('button', { name: 'Train models' }));
    expect(await screen.findByText('Cannot reach the Sieve backend.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Train models' })).not.toBeDisabled();
  });

  it('renders backend calibration curve, candidate metrics, model switch, and calibration vs confidence guide', async () => {
    api.getModels.mockResolvedValueOnce(comparisonWithTest);
    renderPage();

    expect(await screen.findByText('Calibration and score reliability')).toBeInTheDocument();
    expect(screen.getByText(/Calibration vs\. confidence/i)).toBeInTheDocument();
    expect(screen.getByText(/real conversion rates/i)).toBeInTheDocument();
    expect(screen.getByText(/how sure or extreme/i)).toBeInTheDocument();

    // Defaults to the selected model (xgboost, calibrated with platt)
    const chart = screen.getByTestId('calibration-plotly-chart');
    expect(chart).toHaveAttribute('data-traces', '3');
    expect(screen.getByText('Calibrated probability (platt)')).toBeInTheDocument();
    expect(screen.getByText('Relative ranking (uncalibrated)')).toBeInTheDocument();
    expect(screen.getAllByText('Log loss').length).toBeGreaterThanOrEqual(2);
    expect(
      screen.getByText(
        'Calibration set has 30 rows; isotonic calibration requires at least 1000 rows.',
      ),
    ).toBeInTheDocument();

    // Switching to logistic_regression shows its uncalibrated curve and fallback notice
    await userEvent.click(screen.getByRole('button', { name: 'logistic_regression' }));
    expect(screen.getByTestId('calibration-plotly-chart')).toHaveAttribute('data-traces', '2');
  });

  it('renders calibration warning strings as plain text without HTML injection', async () => {
    const xssPayload = '<script>window.pwned=1</script>';
    const custom = structuredClone(comparisonWithTest);
    custom.models[1].calibration.warnings = [xssPayload];
    api.getModels.mockResolvedValueOnce(custom);

    const { container } = renderPage();
    expect(await screen.findByText(xssPayload)).toBeInTheDocument();
    expect(container.querySelector('script')).toBeNull();
  });

  it('checks all four core models by default (incl. TabPFN), shows attribution, and places PR-AUC next to Precision@K', async () => {
    api.getModels.mockResolvedValueOnce(comparisonWithTest);
    api.train.mockResolvedValueOnce({
      job_id: 'dddddddddddddddddddddddddddddddd',
      session_id: SESSION,
      kind: 'train',
      status: 'SUCCEEDED',
      progress: 1.0,
      message: 'Done',
    });
    api.getModels.mockResolvedValueOnce(comparisonWithTest);

    renderPage();
    await screen.findByText('Holdout test evaluation (touched once)');

    const rfCheckbox = screen.getByLabelText('Random Forest');
    const tabpfnCheckbox = screen.getByLabelText('TabPFN');
    expect(screen.getByLabelText('Logistic Regression')).toBeChecked();
    expect(rfCheckbox).toBeChecked();
    expect(screen.getByLabelText('XGBoost')).toBeChecked();
    expect(tabpfnCheckbox).toBeChecked();

    // Required Prior Labs License v1.1 Section 10 attribution on the Models page
    expect(screen.getByText(/Built with PriorLabs-TabPFN/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Prior Labs License v1.1' })).toHaveAttribute(
      'href',
      'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt',
    );

    // Verify PR-AUC is placed directly next to Precision@K in comparison tables
    const headers = screen.getAllByRole('columnheader').map((el) => el.textContent);
    const prAucIdx = headers.indexOf('PR-AUC');
    expect(prAucIdx).toBeGreaterThan(-1);
    expect(headers[prAucIdx + 1]).toBe('Precision@20');

    await userEvent.click(tabpfnCheckbox);
    expect(tabpfnCheckbox).not.toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: 'Train models' }));

    expect(api.train).toHaveBeenCalledWith(SESSION, {
      models: ['logistic_regression', 'random_forest', 'xgboost'],
    });
  });

  it('shows 95% bootstrap confidence intervals on the holdout test evaluation when present', async () => {
    const withCi = structuredClone(comparisonWithTest);
    withCi.models[1].test_confidence_intervals = {
      pr_auc: { lower: 0.51, upper: 0.67, confidence_level: 0.95, n_bootstrap: 500 },
      brier: { lower: 0.12, upper: 0.2, confidence_level: 0.95, n_bootstrap: 500 },
    };
    api.getModels.mockResolvedValueOnce(withCi);

    renderPage();
    expect(await screen.findByText('0.590 (0.510–0.670)')).toBeInTheDocument();
    expect(screen.getByText(/95% bootstrap confidence intervals/)).toBeInTheDocument();
  });
});
