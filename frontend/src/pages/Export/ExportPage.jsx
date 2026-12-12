import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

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
          <div className="report-summary">
            <span className="report-summary-icon" aria-hidden="true">
              ▤
            </span>
            <div>
              <p className="summary-label">Report overview</p>
              <p>{report.summary}</p>
            </div>
          </div>
          <div className="report-grid">
            <section className="report-panel">
              <h2>Limitations</h2>
              {report.limitations.length ? (
                <ul>
                  {report.limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              ) : (
                <p className="muted">No limitations recorded.</p>
              )}
            </section>
            <section className="report-panel">
              <h2>Your overrides</h2>
              {report.user_overrides.length ? (
                <ul>
                  {report.user_overrides.map((o, i) => (
                    <li key={i}>{o}</li>
                  ))}
                </ul>
              ) : (
                <p className="muted">No warning overrides recorded.</p>
              )}
            </section>
          </div>
          <div className="report-actions">
            <button type="button" onClick={() => download(report)}>
              Download report
            </button>
          </div>
        </>
      )}
    </ApiStates>
  );
}

/** Step 8 (A6, T-034): exportable report incl. warnings, overrides, limitations. */
export default function ExportPage() {
  return (
    <div>
      <PageHeading
        step="Step 8"
        title="Export your report"
        description="Review the summary and limitations, then download a portable report of this analysis."
      />
      <RequireSession>{(id) => <Export sessionId={id} />}</RequireSession>
    </div>
  );
}

Export.propTypes = { sessionId: PropTypes.string.isRequired };
