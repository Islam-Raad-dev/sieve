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

  it('asks for a dataset when no session is loaded', () => {
    renderPage(null);

    expect(screen.getByText(/Upload a CSV of historical leads/)).toBeInTheDocument();
    expect(mockApi.exportReport).not.toHaveBeenCalled();
  });
});
