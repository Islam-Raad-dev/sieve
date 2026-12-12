import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../../api/client.js';
import { SessionProvider } from '../../app/SessionContext.jsx';
import ScorePage from './ScorePage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

const SESSION = '0123456789abcdef0123456789abcdef';

function renderPage(sessionId = SESSION) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={sessionId}>
        <ScorePage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('ScorePage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('scores an uploaded CSV, displays ranked leads, warnings, score type, and CSV download', async () => {
    api.score.mockResolvedValueOnce({
      session_id: SESSION,
      model_name: 'random_forest',
      model_version: 'run_rf_001 (v1.0)',
      score_kind: 'calibrated_probability',
      scored_count: 2,
      leads: [
        { rank: 1, row_index: 1, score: 0.842, top_factors: ['pages_visited: raises score'] },
        { rank: 2, row_index: 0, score: 0.215, top_factors: ['lead_source: lowers score'] },
      ],
      warnings: [
        {
          id: 'scoring-unseen-category-industry',
          severity: 'WARNING',
          code: 'UNSEEN_CATEGORY',
          title: 'New category values',
          message: 'This column has values the model did not see in training.',
          column: 'industry',
          details: { stage: 'scoring' },
        },
      ],
    });

    renderPage();
    expect(await screen.findByText('Upload new leads to rank them.')).toBeInTheDocument();

    const file = new File(['pages_visited,industry\n10,tech\n2,space\n'], 'new_leads.csv', {
      type: 'text/csv',
    });
    await userEvent.upload(screen.getByLabelText('CSV file'), file);
    await userEvent.click(screen.getByRole('button', { name: 'Rank leads' }));

    expect(api.score).toHaveBeenCalledWith(SESSION, file);
    expect(await screen.findByText(/Calibrated probability/)).toBeInTheDocument();
    expect(screen.getByText(/not guarantees that a lead will convert/)).toBeInTheDocument();
    expect(screen.getByText('0.842')).toBeInTheDocument();
    expect(screen.getByText('pages_visited: raises score')).toBeInTheDocument();
    expect(screen.getByText('New category values')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Download ranked CSV' })).toBeEnabled();
  });

  it('displays backend scoring errors safely', async () => {
    api.score.mockRejectedValueOnce(
      new ApiError('VALIDATION_ERROR', 'Required columns are missing: pages_visited.', 422),
    );
    renderPage();
    const file = new File(['other\n1\n'], 'bad.csv', { type: 'text/csv' });
    await userEvent.upload(await screen.findByLabelText('CSV file'), file);
    await userEvent.click(screen.getByRole('button', { name: 'Rank leads' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Required columns are missing');
  });
});
