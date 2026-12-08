import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api, ApiError } from '../../api/client.js';
import mockConfig from '../../api/mocks/config.json';
import mockQuality from '../../api/mocks/quality.json';
import mockSession from '../../api/mocks/session.json';
import QualityPage from './QualityPage.jsx';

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
        <QualityPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

const WARNINGS = mockQuality.findings.filter((f) => f.severity === 'WARNING').map((f) => f.id);

/** A session whose saved setup accepts these warnings. */
const sessionWith = (acknowledged) => ({
  ...structuredClone(mockSession),
  config: { ...mockConfig, acknowledged_warnings: acknowledged },
});

const blockerReport = {
  session_id: SESSION,
  can_continue: false,
  findings: [
    {
      id: 'TOO_FEW_ROWS:dataset',
      severity: 'BLOCKER',
      code: 'TOO_FEW_ROWS',
      title: 'Too few rows',
      message: 'The dataset has too few leads to train and test a model reliably.',
      column: null,
      details: { count: 12, threshold: 100 },
    },
  ],
  thresholds: { min_rows: 100 },
};

describe('QualityPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.getSession.mockResolvedValue(structuredClone(mockSession));
  });

  it('starts from the saved ticks and saves each change with the rest of the setup', async () => {
    api.getSession.mockResolvedValue(sessionWith([WARNINGS[0], 'OLD:dataset']));
    renderPage();
    expect(await screen.findByText(/1 of 3 warnings accepted/)).toBeInTheDocument();
    for (const box of screen.getAllByRole('checkbox')) {
      if (!box.checked) await userEvent.click(box);
    }
    expect(screen.getByText('You accepted every warning.')).toBeInTheDocument();
    expect(screen.getByText('Ready to continue')).toBeInTheDocument();
    const body = api.putConfig.mock.lastCall[1];
    expect([...body.acknowledged_warnings].sort()).toEqual([...WARNINGS].sort());
    expect(body.target_column).toBe(mockConfig.target_column);
    expect(body.confirmed_features).toEqual(mockConfig.confirmed_features);
    expect(body).not.toHaveProperty('session_id');
    expect(body).not.toHaveProperty('updated_at');
  });

  it('undoes the tick and shows the error when saving fails', async () => {
    api.getSession.mockResolvedValue(sessionWith([]));
    api.putConfig.mockRejectedValueOnce(new ApiError('NETWORK_ERROR', 'Not reachable.', 0));
    renderPage();
    await userEvent.click((await screen.findAllByRole('checkbox'))[0]);
    expect(await screen.findByText('Not reachable.')).toBeInTheDocument();
    expect(screen.getAllByRole('checkbox')[0]).not.toBeChecked();
  });

  it('asks for the setup first when none is saved', async () => {
    renderPage();
    expect(await screen.findByText(/Save your setup in Step 2/)).toBeInTheDocument();
    expect(screen.queryByRole('checkbox')).toBeNull();
  });

  it('shows each finding with its column and counts', async () => {
    api.getSession.mockResolvedValue(sessionWith([]));
    renderPage();
    expect(await screen.findByText('Review before continuing')).toBeInTheDocument();
    expect(screen.getByText('3 warnings, 1 info note')).toBeInTheDocument();
    expect(screen.getByText('industry')).toBeInTheDocument();
    expect(screen.getByText('12 (4% of rows) · 2 distinct values')).toBeInTheDocument();
    expect(screen.getAllByRole('checkbox')).toHaveLength(3); // three WARNINGs, no BLOCKER
  });

  it('says the dataset is blocked when a BLOCKER exists, with no way to acknowledge it', async () => {
    api.getQuality.mockResolvedValueOnce(blockerReport);
    renderPage();
    expect(await screen.findByText('Action required')).toBeInTheDocument();
    expect(screen.getByText('Too few rows')).toBeInTheDocument();
    expect(screen.getByText('12 · limit 100')).toBeInTheDocument();
    expect(screen.queryByRole('checkbox')).toBeNull();
    expect(screen.queryByText(/Column:/)).toBeNull();
  });

  it('says there is nothing to acknowledge when every finding is an info note', async () => {
    const note = { ...blockerReport.findings[0], severity: 'INFO' };
    api.getQuality.mockResolvedValueOnce({
      ...blockerReport,
      can_continue: true,
      findings: [note, { ...note, id: 'other' }],
    });
    renderPage();
    expect(await screen.findByText('Ready to continue')).toBeInTheDocument();
    expect(screen.getByText('2 info notes')).toBeInTheDocument();
    expect(screen.getByText('There are no warnings to review.')).toBeInTheDocument();
    expect(screen.queryByRole('checkbox')).toBeNull();
  });

  it('re-checks on request', async () => {
    renderPage();
    await userEvent.click(await screen.findByRole('button', { name: 'Re-check' }));
    expect(api.getQuality).toHaveBeenCalledTimes(2);
    expect(await screen.findByText(/Checked again at/)).toBeInTheDocument();
  });

  it('says the outcome and leakage checks have not run when no setup is saved', async () => {
    renderPage();
    expect(await screen.findByText(/have not run yet/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Step 2' })).toHaveAttribute('href', '/setup');
    expect(screen.queryByText(/Checked again at/)).toBeNull();
  });

  it('hides personal-data notes about columns the model does not use', async () => {
    const pii = (column) => ({
      ...blockerReport.findings[0],
      id: `LIKELY_PII:${column}`,
      severity: 'INFO',
      code: 'LIKELY_PII',
      title: 'Personal data',
      column,
    });
    api.getQuality.mockResolvedValueOnce({
      ...blockerReport,
      findings: [pii('notes'), pii('industry'), blockerReport.findings[0]],
    });
    const withConfig = { ...structuredClone(mockSession), config: mockConfig };
    api.getSession.mockResolvedValueOnce(withConfig).mockResolvedValueOnce(withConfig);
    renderPage();
    expect(await screen.findByText('1 blocker, 1 info note')).toBeInTheDocument();
    expect(screen.getByText('industry')).toBeInTheDocument();
    expect(screen.queryByText('notes')).toBeNull();
    expect(screen.getByText('Too few rows')).toBeInTheDocument();
  });

  it('shows the saved setup the checks used', async () => {
    const withConfig = { ...structuredClone(mockSession), config: mockConfig };
    api.getSession.mockResolvedValueOnce(withConfig).mockResolvedValueOnce(withConfig);
    renderPage();
    expect(await screen.findByText(/Using your saved setup/)).toHaveTextContent(
      `outcome column converted, prediction used "${mockConfig.prediction_moment}"`,
    );
    expect(screen.getByRole('link', { name: 'Change setup' })).toHaveAttribute('href', '/setup');
    expect(screen.queryByText(/have not run yet/)).toBeNull();
  });

  it('shows the backend error message', async () => {
    api.getQuality.mockRejectedValueOnce(
      new ApiError('SESSION_DATA_DAMAGED', 'The session data is damaged.', 409),
    );
    renderPage();
    expect(await screen.findByText('The session data is damaged.')).toBeInTheDocument();
  });

  it('renders column names as plain text', async () => {
    const evil = structuredClone(blockerReport);
    evil.findings[0].column = '<img src=x onerror=alert(1)>';
    api.getQuality.mockResolvedValueOnce(evil);
    const { container } = renderPage();
    expect(await screen.findByText('<img src=x onerror=alert(1)>')).toBeInTheDocument();
    expect(container.querySelector('img')).toBeNull();
  });
});
