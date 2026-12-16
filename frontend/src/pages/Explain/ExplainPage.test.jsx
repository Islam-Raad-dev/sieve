import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Link, MemoryRouter, Route, Routes } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api } from '../../api/client.js';
import { SessionProvider, useSession } from '../../app/SessionContext.jsx';
import ExplainPage from './ExplainPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi() };
});

vi.mock('../../components/PlotlyChart.jsx', () => ({
  PlotlyChart: () => <div role="img" aria-label="Global feature importance" />,
}));

const SESSION = '0123456789abcdef0123456789abcdef';
const OTHER = 'fedcba9876543210fedcba9876543210';
const DISCLAIMER =
  'These numbers describe how the model uses each feature. They do not show cause and effect.';
const UNAVAILABLE_TITLE =
  'SHAP explanations are not supported for this model in the current release.';
const UNAVAILABLE = new ApiError('EXPLANATION_UNAVAILABLE', 'No explanations for this model.', 422);

const context = {
  run_id: 'run_lr_first',
  attribution_unit: 'log_odds',
  score_kind: 'calibrated_probability',
  validation_row_count: 7,
  provenance: 'stratified_replay',
};

function globalResult(overrides = {}) {
  return {
    session_id: SESSION,
    model_name: 'logistic_regression',
    method: 'shap',
    features: [{ feature: 'Industry', mean_abs_contribution: 0.4 }],
    plot: null,
    context,
    explained_row_count: 7,
    disclaimer: DISCLAIMER,
    ...overrides,
  };
}

function localResult(overrides = {}) {
  return {
    session_id: SESSION,
    model_name: 'logistic_regression',
    row_index: 0,
    score: 0.55,
    base_value: -0.1,
    base_model_output: 0.2,
    calibrated_probability: 0.61,
    contributions: [
      { feature: 'Industry', contribution: 0.4 },
      { feature: 'Company size', contribution: -0.1 },
    ],
    context,
    disclaimer: DISCLAIMER,
    ...overrides,
  };
}

function SwitchSession() {
  const { setSessionId } = useSession();
  return <button onClick={() => setSessionId(OTHER)}>Switch session</button>;
}

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/explain']}>
      <SessionProvider initialSessionId={SESSION}>
        <Routes>
          <Route path="/explain" element={<ExplainPage />} />
          <Route path="/models" element={<Link to="/explain">Back to Explain</Link>} />
        </Routes>
        <SwitchSession />
      </SessionProvider>
    </MemoryRouter>,
  );
}

function deferredCall(mock) {
  let resolve;
  let reject;
  mock.mockReturnValueOnce(
    new Promise((done, fail) => {
      resolve = done;
      reject = fail;
    }),
  );
  return { resolve, reject };
}

async function setRow(user, row) {
  const input = await screen.findByRole('spinbutton', { name: 'Validation row' });
  await user.clear(input);
  await user.type(input, row);
}

describe('ExplainPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.explainGlobal
      .mockReset()
      .mockImplementation(async (id) => globalResult({ session_id: id }));
    api.explainLocal.mockReset();
  });

  it('explains global SHAP unavailability without an error, retry, or model selection change', async () => {
    api.explainGlobal.mockRejectedValueOnce(UNAVAILABLE);
    renderPage();

    expect(await screen.findByText(UNAVAILABLE_TITLE)).toBeVisible();
    const status = screen.getByRole('status');
    expect(status).toHaveTextContent(UNAVAILABLE_TITLE);
    expect(status).toHaveTextContent(
      "Lead scoring and ranking remain supported. You can review the model's evaluation metrics and calibration information on the Models page.",
    );
    expect(within(status).getByRole('link', { name: 'Models page' })).toHaveAttribute(
      'href',
      '/models',
    );
    expect(within(status).getByText(/Built with PriorLabs-TabPFN/)).toBeVisible();
    expect(within(status).getByRole('link', { name: 'Prior Labs License v1.1' })).toHaveAttribute(
      'href',
      'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt',
    );
    expect(screen.getByText(/SHAP explanations for supported models/)).toBeVisible();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Try again' })).not.toBeInTheDocument();
    expect(
      screen.queryByRole('img', { name: 'Global feature importance' }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole('spinbutton', { name: 'Validation row' })).not.toBeInTheDocument();
    expect(api.explainGlobal).toHaveBeenCalledExactlyOnceWith(SESSION);
    expect(api.explainLocal).not.toHaveBeenCalled();
    expect(api.getModels).not.toHaveBeenCalled();
    expect(api.putConfig).not.toHaveBeenCalled();
    expect(api.train).not.toHaveBeenCalled();
  });

  it('clears the previous explanation when the current local request reports unavailability', async () => {
    const user = userEvent.setup();
    const newer = { ...context, run_id: 'run_xgb_new' };
    api.explainGlobal
      .mockResolvedValueOnce(globalResult({ plot: {} }))
      .mockResolvedValueOnce(globalResult({ model_name: 'xgboost', context: newer, plot: {} }));
    api.explainLocal.mockResolvedValueOnce(localResult()).mockRejectedValueOnce(UNAVAILABLE);
    renderPage();

    await user.click(await screen.findByRole('button', { name: 'Explain row' }));
    expect(
      await screen.findByRole('table', { name: 'Contributions for validation row 1' }),
    ).toBeVisible();
    expect(screen.getByRole('img', { name: 'Global feature importance' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Explain row' }));

    expect(await screen.findByText(UNAVAILABLE_TITLE)).toBeVisible();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    expect(
      screen.queryByRole('img', { name: 'Global feature importance' }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Refresh global explanation' }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole('spinbutton', { name: 'Validation row' })).not.toBeInTheDocument();
    expect(api.explainGlobal).toHaveBeenCalledExactlyOnceWith(SESSION);

    await user.click(screen.getByRole('link', { name: 'Models page' }));
    await user.click(screen.getByRole('link', { name: 'Back to Explain' }));
    expect(await screen.findByText(/XGBoost · run_xgb_new/)).toBeVisible();
    expect(screen.getByRole('img', { name: 'Global feature importance' })).toBeVisible();
    expect(screen.getByRole('spinbutton', { name: 'Validation row' })).toHaveValue(1);
    expect(screen.queryByText(UNAVAILABLE_TITLE)).not.toBeInTheDocument();
  });

  it('shows the validation cohort and signed local contributions alongside calibrated output', async () => {
    const user = userEvent.setup();
    api.explainLocal.mockResolvedValueOnce(localResult({ row_index: 6 }));
    renderPage();
    expect(await screen.findByText(/Logistic Regression · run_lr_first/)).toBeInTheDocument();
    expect(screen.getByText(/7 of 7 rows explained/)).toHaveTextContent('Stratified split replay');
    await setRow(user, '7');
    await user.click(screen.getByRole('button', { name: 'Explain row' }));
    expect(api.explainLocal).toHaveBeenCalledWith(SESSION, 6);
    const table = await screen.findByRole('table', { name: 'Contributions for validation row 7' });
    expect(within(table).getByText('+0.4000')).toBeInTheDocument();
    expect(within(table).getByText('-0.1000')).toBeInTheDocument();
    expect(screen.getByText('Base model output (log-odds)')).toBeInTheDocument();
    expect(screen.getByText('Raw class-1 score')).toBeInTheDocument();
    expect(screen.getByText('61.0%')).toBeInTheDocument();
    expect(screen.getByText(/calibration is applied separately/)).toBeInTheDocument();
    expect(screen.getAllByText(DISCLAIMER)).toHaveLength(2);
  });

  it.each([
    [null, '—'],
    [0, '0.0000'],
    [0.2, '0.2000'],
  ])(
    'renders base output %s separately from the score and calibration',
    async (value, displayed) => {
      const user = userEvent.setup();
      api.explainLocal.mockResolvedValueOnce(localResult({ base_model_output: value }));
      renderPage();
      await user.click(await screen.findByRole('button', { name: 'Explain row' }));

      const baseOutput = await screen.findByText('Base model output (log-odds)');
      expect(baseOutput.nextElementSibling).toHaveTextContent(displayed);
      expect(screen.getByText('Raw class-1 score').nextElementSibling).toHaveTextContent('0.5500');
      expect(
        screen.getByText('Estimated conversion probability').nextElementSibling,
      ).toHaveTextContent('61.0%');
    },
  );

  it('validates the visible row range and displays relative RF units', async () => {
    const user = userEvent.setup();
    const forest = {
      ...context,
      attribution_unit: 'class_1_probability',
      score_kind: 'relative_score',
    };
    api.explainGlobal.mockResolvedValueOnce(
      globalResult({ model_name: 'random_forest', context: forest }),
    );
    api.explainLocal.mockResolvedValueOnce(
      localResult({ context: forest, calibrated_probability: null }),
    );
    renderPage();
    await setRow(user, '8');
    await user.click(screen.getByRole('button', { name: 'Explain row' }));
    expect(screen.getByRole('alert')).toHaveTextContent('Choose a whole number from 1 to 7.');
    expect(api.explainLocal).not.toHaveBeenCalled();
    await setRow(user, '1');
    await user.click(screen.getByRole('button', { name: 'Explain row' }));
    expect(await screen.findByText('Relative score')).toBeInTheDocument();
    expect(screen.getByText('Base model output (class-1 probability)')).toBeInTheDocument();
    expect(screen.queryByText('Estimated conversion probability')).not.toBeInTheDocument();
  });

  it('keeps global results while local errors and a changed run require a refresh', async () => {
    const user = userEvent.setup();
    const newer = { ...context, run_id: 'run_lr_new' };
    api.explainLocal
      .mockRejectedValueOnce(new ApiError('SESSION_CORRUPTED', 'The saved split is damaged.', 409))
      .mockResolvedValueOnce(localResult({ context: newer }));
    renderPage();
    await user.click(await screen.findByRole('button', { name: 'Explain row' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('The saved split is damaged.');
    await user.click(screen.getByRole('button', { name: 'Explain row' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('The selected run changed.');
    expect(screen.getByText(/Logistic Regression · run_lr_first/)).toBeInTheDocument();
    expect(screen.queryByText('61.0%')).not.toBeInTheDocument();
    api.explainGlobal.mockResolvedValueOnce(globalResult({ context: newer }));
    await user.click(screen.getByRole('button', { name: 'Refresh global explanation' }));
    expect(await screen.findByText(/Logistic Regression · run_lr_new/)).toBeInTheDocument();
  });

  it('discards a delayed local result after the row or session changes', async () => {
    const user = userEvent.setup();
    const { resolve: old } = deferredCall(api.explainLocal);
    const { resolve: next } = deferredCall(api.explainLocal);
    renderPage();
    const submit = await screen.findByRole('button', { name: 'Explain row' });
    await user.click(submit);
    expect(screen.getByRole('status')).toHaveTextContent('Explaining validation row…');
    expect(submit).toBeDisabled();
    await setRow(user, '2');
    await user.click(submit);
    await act(async () => old(localResult()));
    expect(screen.queryByRole('table', { name: /Contributions for validation row/ })).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Switch session' }));
    await act(async () => next(localResult({ row_index: 1 })));
    expect(await screen.findByRole('spinbutton', { name: 'Validation row' })).toHaveValue(1);
    expect(screen.queryByRole('table', { name: /Contributions for validation row/ })).toBeNull();
    expect(api.explainGlobal).toHaveBeenLastCalledWith(OTHER);
  });

  it('keeps the newer local explanation when an obsolete row request reports unavailability', async () => {
    const user = userEvent.setup();
    const stale = deferredCall(api.explainLocal);
    api.explainLocal.mockResolvedValueOnce(localResult({ row_index: 1 }));
    renderPage();

    await user.click(await screen.findByRole('button', { name: 'Explain row' }));
    await setRow(user, '2');
    await user.click(screen.getByRole('button', { name: 'Explain row' }));
    const newer = await screen.findByRole('table', { name: 'Contributions for validation row 2' });
    await act(async () => stale.reject(UNAVAILABLE));

    expect(newer).toBeVisible();
    expect(screen.queryByText(UNAVAILABLE_TITLE)).not.toBeInTheDocument();
  });

  it('keeps the refreshed global run when a local request for the previous run reports unavailability', async () => {
    const user = userEvent.setup();
    const stale = deferredCall(api.explainLocal);
    const newer = { ...context, run_id: 'run_lr_new' };
    api.explainGlobal.mockResolvedValueOnce(globalResult());
    const refreshed = deferredCall(api.explainGlobal);
    renderPage();

    await user.click(await screen.findByRole('button', { name: 'Explain row' }));
    await user.click(screen.getByRole('button', { name: 'Refresh global explanation' }));
    await act(async () => stale.reject(UNAVAILABLE));
    await act(async () => refreshed.resolve(globalResult({ context: newer })));

    expect(await screen.findByText(/Logistic Regression · run_lr_new/)).toBeVisible();
    expect(screen.getByRole('spinbutton', { name: 'Validation row' })).toHaveValue(1);
    expect(screen.queryByText(UNAVAILABLE_TITLE)).not.toBeInTheDocument();
  });

  it('discards local unavailability from a previous session', async () => {
    const user = userEvent.setup();
    const stale = deferredCall(api.explainLocal);
    renderPage();

    await user.click(await screen.findByRole('button', { name: 'Explain row' }));
    await user.click(screen.getByRole('button', { name: 'Switch session' }));
    const row = await screen.findByRole('spinbutton', { name: 'Validation row' });
    await act(async () => stale.reject(UNAVAILABLE));

    expect(api.explainGlobal).toHaveBeenLastCalledWith(OTHER);
    expect(row).toBeVisible();
    expect(screen.queryByText(UNAVAILABLE_TITLE)).not.toBeInTheDocument();
  });

  it.each([
    ['VALIDATION_ERROR', 'This run has no verified saved validation split.', 422],
    ['VALIDATION_ERROR', 'No trained model was found. Train a model first.', 422],
    ['VALIDATION_ERROR', UNAVAILABLE.message, 422],
    ['SESSION_CORRUPTED', 'The saved split is damaged.', 409],
    ['NETWORK_ERROR', 'Could not reach the server.', 0],
  ])('preserves %s with the message "%s"', async (code, message, status) => {
    api.explainGlobal.mockRejectedValueOnce(new ApiError(code, message, status));
    renderPage();

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent(message);
    expect(within(alert).getByRole('button', { name: 'Try again' })).toBeVisible();
    expect(screen.queryByText(UNAVAILABLE_TITLE)).not.toBeInTheDocument();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    expect(api.explainLocal).not.toHaveBeenCalled();
  });
});
