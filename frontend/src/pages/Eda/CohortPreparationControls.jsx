import { useEffect, useRef, useState } from 'react';
import PropTypes from 'prop-types';

/**
 * Provisional local client v1, injected only by an approved lifecycle integration.
 * getStatus(sessionId) -> {session_id,status,revision,identity_sha256?,job_id?};
 * prepare(sessionId,{seed}) -> existing JobResponse; getJob(sessionId,jobId) -> JobResponse.
 * This component has no default API client and is not mounted by the production route.
 * A ready response is service-supplied state, not proof of authority performed by the UI.
 */
export function CohortPreparationControls({
  sessionId,
  client,
  onReady,
  children,
  seed = 42,
  pollIntervalMs = 1000,
  pollLimit = 60,
}) {
  const [state, setState] = useState({ phase: 'loading' });
  const [refresh, setRefresh] = useState(0);
  const generation = useRef(0);
  const readyCallback = useRef(onReady);
  readyCallback.current = onReady;

  useEffect(() => {
    const request = ++generation.current;
    let timer;
    let disposed = false;
    let polls = 0;
    const current = () => !disposed && request === generation.current;
    const fail = () => current() && setState({ phase: 'invalid' });
    if (
      !Number.isSafeInteger(pollLimit) ||
      pollLimit < 1 ||
      !Number.isFinite(pollIntervalMs) ||
      pollIntervalMs < 0 ||
      !Number.isSafeInteger(seed) ||
      seed < 0 ||
      seed >= 2 ** 32
    ) {
      fail();
      return () => {
        disposed = true;
      };
    }
    const inspect = async () => {
      try {
        const status = await client.getStatus(sessionId);
        if (!current()) return;
        if (
          status?.session_id !== sessionId ||
          !Number.isSafeInteger(status.revision) ||
          status.revision < 1
        ) {
          fail();
          return;
        }
        if (status.status === 'ready' && /^[0-9a-f]{64}$/.test(status.identity_sha256 || '')) {
          const reference = {
            session_id: sessionId,
            revision: status.revision,
            identity_sha256: status.identity_sha256,
          };
          setState({ phase: 'ready', reference });
          readyCallback.current?.(reference);
        } else if (
          status.status === 'preparing' &&
          typeof status.job_id === 'string' &&
          status.job_id
        ) {
          setState({ phase: 'preparing' });
          timer = setTimeout(() => poll(status.job_id), pollIntervalMs);
        } else fail();
      } catch (error) {
        if (!current()) return;
        const phase =
          error?.code === 'COHORT_NOT_READY'
            ? 'missing'
            : error?.code === 'STALE_COHORT'
              ? 'stale'
              : 'invalid';
        setState({ phase });
      }
    };
    const poll = async (jobId) => {
      if (!current()) return;
      if (polls >= pollLimit) {
        setState({ phase: 'waiting' });
        return;
      }
      ++polls;
      try {
        const job = await client.getJob(sessionId, jobId);
        if (!current()) return;
        if (job?.session_id !== sessionId || job.job_id !== jobId) {
          fail();
          return;
        }
        if (job.status === 'SUCCEEDED')
          await inspect(); // Re-read state; never trust job result as authority.
        else if (job.status === 'FAILED' || job.status === 'INTERRUPTED')
          setState({ phase: job.status.toLowerCase() });
        else if (job.status === 'RUNNING' || job.status === 'QUEUED')
          timer = setTimeout(() => poll(jobId), pollIntervalMs);
        else fail();
      } catch {
        fail();
      }
    };
    setState({ phase: 'loading' });
    inspect();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, [sessionId, client, refresh, pollIntervalMs, pollLimit, seed]);

  async function prepare() {
    const request = generation.current;
    setState({ phase: 'submitting' });
    try {
      const job = await client.prepare(sessionId, { seed });
      if (request !== generation.current) return;
      if (job?.session_id !== sessionId || typeof job.job_id !== 'string' || !job.job_id) {
        setState({ phase: 'invalid' });
        return;
      }
      // The owner resolves whether this job reused a cohort or created a new revision.
      setRefresh((value) => value + 1);
    } catch {
      if (request === generation.current) setState({ phase: 'failed' });
    }
  }

  const labels = {
    loading: 'Checking training cohort…',
    missing: 'Prepare a Full training cohort to continue.',
    stale: 'The training cohort is stale. Prepare it explicitly again.',
    submitting: 'Requesting cohort preparation…',
    preparing: 'Preparing training cohort…',
    waiting: 'Preparation is taking longer. Check its status again.',
    failed: 'Cohort preparation failed. Check the status before trying again.',
    interrupted: 'Cohort preparation was interrupted. Check the status before trying again.',
    invalid: 'The cohort reference could not be verified. Check the session and refresh.',
  };
  return (
    <section aria-label="Training cohort preparation">
      <p role={['invalid', 'failed', 'interrupted'].includes(state.phase) ? 'alert' : 'status'}>
        {state.phase === 'ready'
          ? `Full training cohort prepared (revision ${state.reference.revision}).`
          : labels[state.phase]}
      </p>
      {['missing', 'stale'].includes(state.phase) ? (
        <button type="button" onClick={prepare}>
          Prepare training cohort
        </button>
      ) : null}
      {!['loading', 'submitting', 'preparing'].includes(state.phase) ? (
        <button
          type="button"
          onClick={() => {
            setState({ phase: 'loading' });
            setRefresh((value) => value + 1);
          }}
        >
          Refresh cohort status
        </button>
      ) : null}
      {state.phase === 'ready' && children ? children(state.reference) : null}
    </section>
  );
}

CohortPreparationControls.propTypes = {
  sessionId: PropTypes.string.isRequired,
  client: PropTypes.shape({
    getStatus: PropTypes.func.isRequired,
    prepare: PropTypes.func.isRequired,
    getJob: PropTypes.func.isRequired,
  }).isRequired,
  onReady: PropTypes.func,
  children: PropTypes.func,
  seed: PropTypes.number,
  pollIntervalMs: PropTypes.number,
  pollLimit: PropTypes.number,
};
