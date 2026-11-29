import PropTypes from 'prop-types';
import { useState } from 'react';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { FindingList } from '../../components/FindingList.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

function QualityReport({ sessionId }) {
  const result = useApi(() => api.getQuality(sessionId), [sessionId]);
  const [ack, setAck] = useState([]);
  const toggle = (id) => setAck((a) => (a.includes(id) ? a.filter((x) => x !== id) : [...a, id]));
  return (
    <ApiStates result={result}>
      {(report) => (
        <>
          <div className={`quality-summary ${report.can_continue ? 'is-ready' : 'is-blocked'}`}>
            <span className="quality-summary-icon" aria-hidden="true">
              {report.can_continue ? '✓' : '!'}
            </span>
            <div>
              <strong>
                {report.can_continue ? 'Review before continuing' : 'Action required'}
              </strong>
              <p>
                {report.can_continue
                  ? 'You can continue after reviewing and acknowledging any warnings.'
                  : 'This dataset cannot be used until the blockers below are fixed.'}
              </p>
            </div>
            <span className="quality-count">
              {report.findings.length} finding{report.findings.length === 1 ? '' : 's'}
            </span>
          </div>
          <p className="muted">
            Outcome checks (one outcome only, too few converted leads) need the outcome column from{' '}
            <Link to="/setup">Step 2</Link>. Re-check after saving or changing the setup.{' '}
            <button type="button" onClick={result.reload}>
              Re-check
            </button>
          </p>
          <FindingList findings={report.findings} acknowledged={ack} onToggleAcknowledge={toggle} />
        </>
      )}
    </ApiStates>
  );
}

/** Step 3 (A1, T-012/T-013/T-014): data quality, leakage, and PII findings. */
export default function QualityPage() {
  return (
    <div>
      <PageHeading
        step="Step 3"
        title="Data quality check"
        description="Check for data issues, leakage, and sensitive information before training."
      />
      <RequireSession>{(id) => <QualityReport sessionId={id} />}</RequireSession>
    </div>
  );
}

QualityReport.propTypes = { sessionId: PropTypes.string.isRequired };
