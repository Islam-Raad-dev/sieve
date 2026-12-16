import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api } from '../../api/client.js';
import { SessionProvider, useSession } from '../../app/SessionContext.jsx';
import ScorePage from './ScorePage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

const SESSION = '0123456789abcdef0123456789abcdef';
const OTHER = 'fedcba9876543210fedcba9876543210';

function SwitchSession() {
  const { setSessionId } = useSession();
  return (
    <button type="button" onClick={() => setSessionId(OTHER)}>
      Switch session
    </button>
  );
}

function renderPage() {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={SESSION}>
        <ScorePage />
        <SwitchSession />
      </SessionProvider>
    </MemoryRouter>,
  );
}

function result(overrides = {}) {
  return {
    session_id: SESSION,
    model_name: 'xgboost',
    model_version: 'run_xgb_1 (v1.0)',
    score_kind: 'relative_score',
    scored_count: 2,
    leads: [
      { rank: 1, row_index: 3, score: 0.91234, top_factors: ['Industry: raises score'] },
      { rank: 2, row_index: 0, score: 0.91231, top_factors: [] },
    ],
    warnings: [],
    ...overrides,
  };
}

function deferredResult() {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  api.score.mockReturnValueOnce(promise);
  return resolve;
}

const csv = (name = 'new-leads.csv') => new File(['age\n30\n'], name, { type: 'text/csv' });

async function submit(user, file = csv()) {
  await user.upload(await screen.findByLabelText('CSV file'), file);
  await user.click(screen.getByRole('button', { name: 'Rank leads' }));
}

describe('ScorePage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.score.mockReset();
  });

  it('shows TabPFN ranks and attribution with an explicit unavailable-factors finding', async () => {
    api.score.mockResolvedValueOnce(
      result({
        model_name: 'tabpfn',
        model_version: 'run_tabpfn_1 (v2)',
        score_kind: 'calibrated_probability',
        scored_count: 1,
        leads: [{ rank: 1, row_index: 0, score: 0.618, top_factors: [] }],
        warnings: [
          {
            id: 'scoring-top-factors-unavailable',
            code: 'TOP_FACTORS_UNAVAILABLE',
            severity: 'INFO',
            title: 'Top factors unavailable',
            message: 'SHAP factors are unavailable for the TabPFN v2 model.',
          },
        ],
      }),
    );
    renderPage();
    await submit(userEvent.setup());

    expect(await screen.findByText(/1 leads ranked by TabPFN/)).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: '61.8%' })).toBeInTheDocument();
    expect(screen.getByText('SHAP factors are unavailable for the TabPFN v2 model.')).toBeVisible();
    expect(screen.getByText(/Built with PriorLabs-TabPFN/)).toBeVisible();
    expect(screen.queryByRole('columnheader', { name: 'SHAP factors' })).not.toBeInTheDocument();
  });

  it('submits one request, renders relative ranks in backend order, and displays base factors', async () => {
    const user = userEvent.setup();
    const resolve = deferredResult();
    const file = csv();
    renderPage();

    expect(await screen.findByRole('button', { name: 'Rank leads' })).toBeDisabled();
    await submit(user, file);
    expect(api.score).toHaveBeenCalledWith(SESSION, file);
    expect(screen.getByRole('status')).toHaveTextContent('Scoring…');
    const busy = screen.getByRole('button', { name: 'Ranking leads…' });
    expect(busy).toBeDisabled();
    fireEvent.submit(busy.form);
    expect(api.score).toHaveBeenCalledTimes(1);

    await act(async () => resolve(result()));
    expect(screen.getByText('2 leads ranked by XGBoost · run_xgb_1 (v1.0)')).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: 'Relative score' })).toBeInTheDocument();
    const rows = within(screen.getByRole('table')).getAllByRole('row').slice(1);
    expect(
      rows.map((row) =>
        within(row)
          .getAllByRole('cell')
          .map((cell) => cell.textContent),
      ),
    ).toEqual([
      ['1', '4', '0.912', 'Industry: raises score'],
      ['2', '1', '0.912', 'No factors shown'],
    ]);
    expect(screen.getByText(/fitted base model in log-odds units/)).toHaveTextContent(
      'These numbers describe how the model uses each feature. They do not show cause and effect.',
    );
  });

  it('labels calibrated probabilities and keeps ranks visible when factors are unavailable', async () => {
    const user = userEvent.setup();
    api.score.mockResolvedValueOnce(
      result({
        model_name: 'random_forest',
        score_kind: 'calibrated_probability',
        leads: [{ rank: 1, row_index: 0, score: 0.618, top_factors: [] }],
        scored_count: 1,
        warnings: [
          {
            id: 'scoring-top-factors-unavailable',
            code: 'TOP_FACTORS_UNAVAILABLE',
            severity: 'INFO',
            title: 'Top factors unavailable',
            message: 'The ranking is shown without the top factors for each lead.',
          },
        ],
      }),
    );
    renderPage();
    await submit(user);

    expect(
      await screen.findByRole('columnheader', { name: 'Estimated conversion probability' }),
    ).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: '61.8%' })).toBeInTheDocument();
    expect(screen.getByText(/base model in class-1 probability units/)).toHaveTextContent(
      'Saved calibration is applied separately.',
    );
    const findings = screen.getByRole('list', { name: 'Scoring findings' });
    expect(within(findings).getByText('INFO')).toBeInTheDocument();
    expect(within(findings).getByText('Top factors unavailable')).toBeInTheDocument();
  });

  it('blocks an invalid file, shows structured failures, and accepts a replacement', async () => {
    const user = userEvent.setup({ applyAccept: false });
    api.score
      .mockRejectedValueOnce(new ApiError('SESSION_CORRUPTED', 'The saved model is damaged.', 409))
      .mockResolvedValueOnce(result());
    renderPage();

    await user.upload(await screen.findByLabelText('CSV file'), csv('leads.txt'));
    expect(screen.getByRole('alert')).toHaveTextContent('Choose a non-empty CSV file.');
    expect(screen.getByRole('button', { name: 'Rank leads' })).toBeDisabled();
    expect(api.score).not.toHaveBeenCalled();

    await submit(user);
    expect(await screen.findByRole('alert')).toHaveTextContent('The saved model is damaged.');
    expect(screen.getByRole('alert')).toHaveTextContent('SESSION_CORRUPTED');
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    const replacement = csv('replacement.csv');
    await submit(user, replacement);
    expect(await screen.findByRole('table')).toBeInTheDocument();
    expect(api.score).toHaveBeenLastCalledWith(SESSION, replacement);
  });

  it('keeps the newest upload result when a previous response arrives late', async () => {
    const user = userEvent.setup();
    const resolveOld = deferredResult();
    api.score.mockResolvedValueOnce(result({ model_version: 'newest-run' }));
    renderPage();
    await submit(user, csv('first.csv'));
    await submit(user, csv('second.csv'));
    expect(await screen.findByText(/newest-run/)).toBeInTheDocument();
    await act(async () => resolveOld(result({ model_version: 'older-run' })));
    expect(screen.queryByText(/older-run/)).not.toBeInTheDocument();
    expect(screen.getByText(/newest-run/)).toBeInTheDocument();
  });

  it('clears the upload when the session changes and rejects a mismatched response session', async () => {
    const user = userEvent.setup();
    const resolveOld = deferredResult();
    api.score.mockResolvedValueOnce(result());
    renderPage();
    await submit(user);
    await user.click(screen.getByRole('button', { name: 'Switch session' }));
    expect(await screen.findByRole('button', { name: 'Rank leads' })).toBeDisabled();
    const file = csv('other.csv');
    await submit(user, file);
    expect(api.score).toHaveBeenLastCalledWith(OTHER, file);
    expect(await screen.findByRole('alert')).toHaveTextContent('different session');
    await act(async () => resolveOld(result()));
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
  });
});
