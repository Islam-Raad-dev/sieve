import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import { CohortPreparationControls } from './CohortPreparationControls.jsx';

const SESSION = '0123456789abcdef0123456789abcdef';
const JOB = 'job_synthetic';
const ready = {
  session_id: SESSION,
  status: 'ready',
  revision: 3,
  identity_sha256: 'a'.repeat(64),
};
function client() {
  return { getStatus: vi.fn(), prepare: vi.fn(), getJob: vi.fn() };
}
function show(service, props = {}) {
  return render(
    <CohortPreparationControls
      sessionId={SESSION}
      client={service}
      pollIntervalMs={1}
      {...props}
    />,
  );
}

it('reads status without automatically preparing any cohort', async () => {
  const service = client();
  service.getStatus.mockRejectedValue({ code: 'COHORT_NOT_READY' });
  show(service);
  expect(
    await screen.findByRole('button', { name: 'Prepare training cohort' }),
  ).toBeInTheDocument();
  expect(service.prepare).not.toHaveBeenCalled();
  expect(service.getJob).not.toHaveBeenCalled();
});

it('prepares only on click, polls the job and rechecks the authoritative status', async () => {
  const service = client();
  const onReady = vi.fn();
  service.getStatus
    .mockRejectedValueOnce({ code: 'COHORT_NOT_READY' })
    .mockResolvedValueOnce({ session_id: SESSION, status: 'preparing', revision: 3, job_id: JOB })
    .mockResolvedValueOnce(ready);
  service.prepare.mockResolvedValue({ session_id: SESSION, job_id: JOB });
  service.getJob.mockResolvedValue({
    session_id: SESSION,
    job_id: JOB,
    status: 'SUCCEEDED',
    result: { identity_sha256: 'UNTRUSTED_JOB_RESULT' },
  });
  show(service, { onReady });
  await userEvent.click(await screen.findByRole('button', { name: 'Prepare training cohort' }));
  expect(
    await screen.findByText('Full training cohort prepared (revision 3).'),
  ).toBeInTheDocument();
  expect(service.prepare).toHaveBeenCalledExactlyOnceWith(SESSION, { seed: 42 });
  expect(service.getStatus).toHaveBeenCalledTimes(3);
  expect(onReady).toHaveBeenCalledExactlyOnceWith({
    session_id: SESSION,
    revision: 3,
    identity_sha256: 'a'.repeat(64),
  });
});

it.each([
  { ...ready, session_id: 'wrong' },
  { ...ready, revision: 0 },
  { ...ready, revision: true },
  { ...ready, identity_sha256: 'bad' },
  { ...ready, status: 'unknown' },
  {},
])('fails closed for invalid ready metadata', async (status) => {
  const service = client();
  const onReady = vi.fn();
  service.getStatus.mockResolvedValue(status);
  show(service, { onReady });
  expect(await screen.findByRole('alert')).toHaveTextContent('could not be verified');
  expect(onReady).not.toHaveBeenCalled();
  expect(service.prepare).not.toHaveBeenCalled();
});

it('requires an explicit click after stale state, without silently regenerating', async () => {
  const service = client();
  service.getStatus.mockRejectedValue({ code: 'STALE_COHORT' });
  show(service);
  expect(await screen.findByText(/is stale/)).toBeInTheDocument();
  expect(service.prepare).not.toHaveBeenCalled();
});

it.each(['FAILED', 'INTERRUPTED'])(
  'handles %s jobs and never trusts their result',
  async (status) => {
    const service = client();
    const onReady = vi.fn();
    service.getStatus.mockResolvedValue({
      session_id: SESSION,
      status: 'preparing',
      revision: 1,
      job_id: JOB,
    });
    service.getJob.mockResolvedValue({ session_id: SESSION, job_id: JOB, status, result: ready });
    show(service, { onReady });
    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(onReady).not.toHaveBeenCalled();
    expect(service.prepare).not.toHaveBeenCalled();
  },
);

it('bounds polling without pretending the server job failed', async () => {
  const service = client();
  service.getStatus.mockResolvedValue({
    session_id: SESSION,
    status: 'preparing',
    revision: 1,
    job_id: JOB,
  });
  service.getJob.mockResolvedValue({ session_id: SESSION, job_id: JOB, status: 'RUNNING' });
  show(service, { pollLimit: 2 });
  expect(await screen.findByText(/taking longer/)).toBeInTheDocument();
  expect(service.getJob).toHaveBeenCalledTimes(2);
  expect(service.prepare).not.toHaveBeenCalled();
});

it('discards stale session responses', async () => {
  const service = client();
  let resolveOld;
  const onReady = vi.fn();
  service.getStatus
    .mockReturnValueOnce(
      new Promise((done) => {
        resolveOld = done;
      }),
    )
    .mockResolvedValueOnce({ ...ready, session_id: 'f'.repeat(32), revision: 4 });
  const { rerender } = show(service, { onReady });
  rerender(
    <CohortPreparationControls sessionId={'f'.repeat(32)} client={service} onReady={onReady} />,
  );
  expect(
    await screen.findByText('Full training cohort prepared (revision 4).'),
  ).toBeInTheDocument();
  resolveOld(ready);
  await waitFor(() => expect(onReady).toHaveBeenCalledTimes(1));
  expect(onReady.mock.calls[0][0].session_id).toBe('f'.repeat(32));
});

it('hides private error details and rejects mismatched jobs', async () => {
  const service = client();
  service.getStatus.mockResolvedValue({
    session_id: SESSION,
    status: 'preparing',
    revision: 1,
    job_id: JOB,
  });
  service.getJob.mockResolvedValue({
    session_id: 'other',
    job_id: JOB,
    status: 'SUCCEEDED',
    private: 'PRIVATE_RECORD',
  });
  show(service);
  expect(await screen.findByRole('alert')).toBeInTheDocument();
  expect(screen.queryByText('PRIVATE_RECORD')).not.toBeInTheDocument();
});

it('bounds succeeded jobs whose cohort is still not ready', async () => {
  const service = client();
  service.getStatus.mockResolvedValue({
    session_id: SESSION,
    status: 'preparing',
    revision: 1,
    job_id: JOB,
  });
  service.getJob.mockResolvedValue({ session_id: SESSION, job_id: JOB, status: 'SUCCEEDED' });
  show(service, { pollLimit: 2 });
  expect(await screen.findByText(/taking longer/)).toBeInTheDocument();
  expect(service.getJob).toHaveBeenCalledTimes(2);
});

it.each([{ pollLimit: NaN }, { pollLimit: 0 }, { pollIntervalMs: Infinity }, { seed: -1 }])(
  'rejects invalid internal operational options without network work',
  async (options) => {
    const service = client();
    show(service, options);
    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(service.getStatus).not.toHaveBeenCalled();
  },
);
