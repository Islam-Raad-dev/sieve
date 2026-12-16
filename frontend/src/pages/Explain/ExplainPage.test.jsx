import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api } from '../../api/client.js';
import { SessionProvider, useSession } from '../../app/SessionContext.jsx';
import ExplainPage from './ExplainPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi() };
});

vi.mock('../../components/PlotlyChart.jsx', () => ({ PlotlyChart: () => null }));

const SESSION = '0123456789abcdef0123456789abcdef';
const OTHER = 'fedcba9876543210fedcba9876543210';
const DISCLAIMER =
  'These numbers describe how the model uses each feature. They do not show cause and effect.';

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
    <MemoryRouter>
      <SessionProvider initialSessionId={SESSION}>
        <ExplainPage />
        <SwitchSession />
      </SessionProvider>
    </MemoryRouter>,
  );
}

function deferredCall(mock) {
  let resolve;
  mock.mockReturnValueOnce(
    new Promise((done) => {
      resolve = done;
    }),
  );
  return resolve;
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
    const old = deferredCall(api.explainLocal);
    const next = deferredCall(api.explainLocal);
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

  it('shows the production provenance error without inventing contributions', async () => {
    api.explainGlobal.mockRejectedValueOnce(
      new ApiError('VALIDATION_ERROR', 'This run has no verified saved validation split.', 422),
    );
    renderPage();
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'no verified saved validation split',
    );
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    expect(api.explainLocal).not.toHaveBeenCalled();
  });
});
