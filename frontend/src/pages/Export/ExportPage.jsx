import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';

function download(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `sieve-report-${report.session_id.slice(0, 8)}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function Export({ sessionId }) {
  const result = useApi(() => api.exportReport(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(report) => (
        <>
          <p>{report.summary}</p>
          <h3>Limitations</h3>
          <ul>
            {report.limitations.map((l, i) => (
              <li key={i}>{l}</li>
            ))}
          </ul>
          <h3>Your overrides</h3>
          <ul>
            {report.user_overrides.map((o, i) => (
              <li key={i}>{o}</li>
            ))}
          </ul>
          <button type="button" onClick={() => download(report)}>
            Download report
          </button>
        </>
      )}
    </ApiStates>
  );
}

/** Step 8 (A6, T-034): exportable report incl. warnings, overrides, limitations. */
export default function ExportPage() {
  return (
    <div>
      <h1>Export report</h1>
      <RequireSession>{(id) => <Export sessionId={id} />}</RequireSession>
    </div>
  );
}

Export.propTypes = { sessionId: PropTypes.string.isRequired };
