import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api as mockApi } from '../../api/client.js';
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

  it('asks the user to upload a dataset before loading session summaries', () => {
    renderPage(null);

    expect(screen.getByText(/Upload a CSV of historical leads/)).toBeInTheDocument();
    expect(mockApi.getQuality).not.toHaveBeenCalled();
  });
});
