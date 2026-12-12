import { useEffect, useState } from 'react';
import { api } from '../../api/client.js';
import { useSession } from '../../app/SessionContext.jsx';
import { useApi } from '../../hooks/useApi.js';
import { InspectionView } from '../../components/InspectionView.jsx';
import { ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

export const DELETE_CONFIRMATION =
  'Delete this session and all its data from this computer? This cannot be undone.';

/** The backend no longer has this session, so its ID is useless and must be forgotten. */
function sessionIsGone(error) {
  return error?.code === 'SESSION_EXPIRED' || error?.code === 'SESSION_NOT_FOUND';
}

export const LOCAL_STORAGE_NOTE =
  'Your data is stored only on the Sieve backend running on this computer. It is not uploaded to the cloud.';

/** Step 1: upload a CSV (A1), see the inspection, or delete the session and its data. */
export default function UploadPage() {
  const { sessionId, setSessionId } = useSession();
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [created, setCreated] = useState(null);
  const [notice, setNotice] = useState(null);

  const existing = useApi(sessionId && !created ? () => api.getSession(sessionId) : null, [
    sessionId,
    created,
  ]);
  const session = created || existing.data;

  useEffect(() => {
    if (sessionIsGone(existing.error)) {
      setNotice(existing.error.message);
      setSessionId(null);
    }
  }, [existing.error, setSessionId]);

  async function upload(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await api.createSession(file);
      setCreated(result);
      setSessionId(result.session_id);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function loadDemo() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await api.createDemoSession();
      setCreated(result);
      setSessionId(result.session_id);
      setNotice('Loaded the offline 1,200-lead demo dataset with recommended setup.');
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (!sessionId || !window.confirm(DELETE_CONFIRMATION)) return;
    setBusy(true);
    setError(null);
    try {
      await api.deleteSession(sessionId);
      setCreated(null);
      setSessionId(null);
    } catch (err) {
      if (sessionIsGone(err)) {
        // Already gone on the backend: clear the page as if the delete had succeeded.
        setCreated(null);
        setSessionId(null);
        setNotice(err.message);
      } else {
        setError(err);
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <PageHeading
        step="Step 1"
        title="Upload historical leads"
        description="Upload a CSV export of past leads that includes whether each lead converted."
      />
      <p className="notice">{LOCAL_STORAGE_NOTE}</p>

      <form onSubmit={upload} className="upload-form">
        <label htmlFor="csv-file">CSV file (UTF-8)</label>
        <input
          id="csv-file"
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
        />
        <button type="submit" disabled={!file || busy}>
          {busy ? 'Uploading…' : 'Upload'}
        </button>
        <button type="button" onClick={loadDemo} disabled={busy}>
          Load offline demo dataset (1,200 leads)
        </button>
      </form>

      {notice ? (
        <p className="notice" role="status">
          {notice}
        </p>
      ) : null}
      {busy ? <LoadingState label="Working…" /> : null}
      {error ? <ErrorState error={error} /> : null}
      {existing.loading ? <LoadingState /> : null}
      {existing.error && !sessionIsGone(existing.error) ? (
        <ErrorState error={existing.error} onRetry={existing.reload} />
      ) : null}

      {session ? (
        <>
          <p className="muted">{session.storage_note}</p>
          <InspectionView inspection={session.inspection} />
          <button type="button" className="danger" onClick={remove} disabled={busy}>
            Delete this session and its data
          </button>
        </>
      ) : null}
    </div>
  );
}
