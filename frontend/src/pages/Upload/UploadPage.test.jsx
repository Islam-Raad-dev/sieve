import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api as mockApi, ApiError } from '../../api/client.js';
import UploadPage, { DELETE_CONFIRMATION } from './UploadPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

const SESSION_ID = '0123456789abcdef0123456789abcdef';
const DELETE_BUTTON = { name: 'Delete this session and its data' };

function renderPage(initialSessionId) {
  return render(
    <MemoryRouter>
      <SessionProvider initialSessionId={initialSessionId}>
        <UploadPage />
      </SessionProvider>
    </MemoryRouter>,
  );
}

async function uploadFile() {
  const file = new File(['a,b\n1,2\n'], 'leads.csv', { type: 'text/csv' });
  await userEvent.upload(screen.getByLabelText('CSV file (UTF-8)'), file);
  await userEvent.click(screen.getByRole('button', { name: 'Upload' }));
}

describe('UploadPage', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.clearAllMocks();
    window.sessionStorage.clear();
  });

  it('tells the user that data is stored locally', () => {
    renderPage();
    expect(screen.getByText(/stored only on the Sieve backend/)).toBeInTheDocument();
  });

  it('uploads and shows the inspection with dataset text as plain text', async () => {
    const { container } = renderPage();
    await uploadFile();
    expect(await screen.findByText('Rows')).toBeInTheDocument();
    expect(screen.getAllByText('300').length).toBeGreaterThan(0);
    expect(screen.getByText(/<script>alert/)).toBeInTheDocument();
    expect(container.querySelector('script')).toBeNull();
  });

  it('loads the pre-configured offline demo session when clicked', async () => {
    renderPage();
    await userEvent.click(
      screen.getByRole('button', { name: 'Load offline demo dataset (1,200 leads)' }),
    );
    expect(mockApi.createDemoSession).toHaveBeenCalledTimes(1);
    expect(
      await screen.findByText(/Loaded the offline 1,200-lead demo dataset/),
    ).toBeInTheDocument();
    expect(window.sessionStorage.getItem('sieve.sessionId')).toBe(SESSION_ID);
  });

  it('shows the backend error message when the upload is rejected', async () => {
    mockApi.createSession.mockRejectedValueOnce(
      new ApiError('MALFORMED_CSV', 'The CSV could not be read.', 400),
    );
    renderPage();
    await uploadFile();
    expect(await screen.findByRole('alert')).toHaveTextContent('The CSV could not be read.');
  });

  it('deletes the session and its data after the user confirms', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderPage();
    await uploadFile();
    await userEvent.click(await screen.findByRole('button', DELETE_BUTTON));
    expect(confirm).toHaveBeenCalledWith(DELETE_CONFIRMATION);
    expect(mockApi.deleteSession).toHaveBeenCalledWith(SESSION_ID);
    expect(screen.queryByText('Rows')).toBeNull();
    expect(window.sessionStorage.getItem('sieve.sessionId')).toBeNull();
  });

  it('keeps the session when the user cancels the delete', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(false);
    renderPage();
    await uploadFile();
    await userEvent.click(await screen.findByRole('button', DELETE_BUTTON));
    expect(mockApi.deleteSession).not.toHaveBeenCalled();
    expect(screen.getByText('Rows')).toBeInTheDocument();
    expect(window.sessionStorage.getItem('sieve.sessionId')).toBe(SESSION_ID);
  });

  it('shows a delete error and keeps the session when the delete fails', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    mockApi.deleteSession.mockRejectedValueOnce(
      new ApiError('NETWORK_ERROR', 'Cannot reach the Sieve backend. Is it running?', 0),
    );
    renderPage();
    await uploadFile();
    await userEvent.click(await screen.findByRole('button', DELETE_BUTTON));
    expect(await screen.findByRole('alert')).toHaveTextContent('Cannot reach the Sieve backend');
    expect(screen.getByText('Rows')).toBeInTheDocument();
  });

  it.each([
    ['SESSION_EXPIRED', 410, 'This session has expired. Please upload your file again.'],
    ['SESSION_NOT_FOUND', 404, 'This session does not exist or was deleted.'],
  ])('forgets a saved session the backend answers %s for', async (code, status, message) => {
    window.sessionStorage.setItem('sieve.sessionId', SESSION_ID);
    mockApi.getSession.mockRejectedValueOnce(new ApiError(code, message, status));
    renderPage(SESSION_ID);
    expect(await screen.findByText(message)).toHaveAttribute('role', 'status');
    expect(screen.queryByRole('alert')).toBeNull();
    expect(window.sessionStorage.getItem('sieve.sessionId')).toBeNull();
    expect(mockApi.getSession).toHaveBeenCalledTimes(1);
  });

  it('clears the page when the session was already gone at delete time', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    mockApi.deleteSession.mockRejectedValueOnce(
      new ApiError('SESSION_NOT_FOUND', 'This session does not exist or was deleted.', 404),
    );
    renderPage();
    await uploadFile();
    await userEvent.click(await screen.findByRole('button', DELETE_BUTTON));
    expect(await screen.findByText(/does not exist or was deleted/)).toHaveAttribute(
      'role',
      'status',
    );
    expect(screen.queryByText('Rows')).toBeNull();
    expect(window.sessionStorage.getItem('sieve.sessionId')).toBeNull();
  });
});
