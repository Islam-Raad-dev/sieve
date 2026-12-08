import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api as mockApi, ApiError } from '../../api/client.js';
import DashboardPage from './DashboardPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

function renderPage(initialSessionId = '0123456789abcdef0123456789abcdef') {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={initialSessionId}>
        <DashboardPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe('DashboardPage', () => {
  beforeEach(() => vi.clearAllMocks());

  it('shows data quality, model, feature, and ranking sections for a loaded session', async () => {
    renderPage();

    expect(await screen.findByRole('heading', { name: 'Data quality' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Models' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Important features' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'New-lead ranking' })).toBeInTheDocument();
    expect(await screen.findByText('xgboost')).toBeInTheDocument();
    expect(await screen.findByText('emails_opened')).toBeInTheDocument();
  });

  describe('data quality card', () => {
    const finding = (id, severity) => ({ id, severity });
    const A = finding('A:x', 'WARNING');
    const B = finding('B:y', 'WARNING');
    const BLOCKER = finding('C:z', 'BLOCKER');

    it.each([
      ['no setup saved', [A, B], null, 'Review before continuing', '2 warnings need review'],
      ['some accepted', [A, B], ['A:x'], 'Review before continuing', '1 warning needs review'],
      ['all accepted', [A, B], ['A:x', 'B:y'], 'Ready to continue', 'All warnings accepted'],
      ['no warnings', [], [], 'Ready to continue', 'No warnings'],
      ['a blocker', [A, BLOCKER], ['A:x', 'C:z'], 'Blocked', 'All warnings accepted'],
    ])('%s', async (_name, findings, acknowledged, status, detail) => {
      mockApi.getQuality.mockResolvedValueOnce({
        findings,
        can_continue: !findings.includes(BLOCKER),
      });
      mockApi.getSession.mockResolvedValue({
        config: acknowledged && { acknowledged_warnings: acknowledged },
      });
      renderPage();

      expect(await screen.findByText(detail)).toBeInTheDocument();
      expect(screen.getByText(status)).toBeInTheDocument();
    });
  });

  it('shows that no models are trained yet without an error', async () => {
    mockApi.getModels.mockRejectedValueOnce(
      new ApiError('NO_TRAINED_MODELS', 'No models have been trained for this session yet.', 404),
    );
    renderPage();

    expect(await screen.findByText('Not trained yet')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Go to models/ })).toHaveAttribute('href', '/models');
    expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
  });

  it('still shows other model errors', async () => {
    mockApi.getModels.mockRejectedValueOnce(
      new ApiError('SESSION_CORRUPTED', 'The session data is damaged.', 409),
    );
    renderPage();

    expect(await screen.findByText('The session data is damaged.')).toBeInTheDocument();
  });

  it('asks the user to upload a dataset before loading session summaries', () => {
    renderPage(null);

    expect(screen.getByText(/Upload a CSV of historical leads/)).toBeInTheDocument();
    expect(mockApi.getQuality).not.toHaveBeenCalled();
  });
});
