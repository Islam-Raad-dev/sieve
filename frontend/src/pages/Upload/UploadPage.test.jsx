import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';
import { api as mockApi, ApiError } from '../../api/client.js';
import UploadPage from './UploadPage.jsx';

vi.mock('../../api/client.js', async (importOriginal) => {
  const original = await importOriginal();
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { ...original, api: makeMockApi(), USE_MOCKS: false };
});

function renderPage() {
  return render(
    <MemoryRouter>
      <SessionProvider>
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
  beforeEach(() => vi.clearAllMocks());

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

  it('shows the backend error message when the upload is rejected', async () => {
    mockApi.createSession.mockRejectedValueOnce(
      new ApiError('MALFORMED_CSV', 'The CSV could not be read.', 400),
    );
    renderPage();
    await uploadFile();
    expect(await screen.findByRole('alert')).toHaveTextContent('The CSV could not be read.');
  });

  it('deletes the session and its data', async () => {
    renderPage();
    await uploadFile();
    await userEvent.click(
      await screen.findByRole('button', { name: 'Delete this session and its data' }),
    );
    expect(mockApi.deleteSession).toHaveBeenCalledWith('0123456789abcdef0123456789abcdef');
    expect(screen.queryByText('Rows')).toBeNull();
  });
});
