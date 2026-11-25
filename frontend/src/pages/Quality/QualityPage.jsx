import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { FindingList } from '../../components/FindingList.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';

function QualityReport({ sessionId }) {
  const result = useApi(() => api.getQuality(sessionId), [sessionId]);
  const [ack, setAck] = useState([]);
  const toggle = (id) => setAck((a) => (a.includes(id) ? a.filter((x) => x !== id) : [...a, id]));
  return (
    <ApiStates result={result}>
      {(report) => (
        <>
          <p>
            {report.can_continue
              ? 'You can continue. Please review the warnings below.'
              : 'This dataset cannot be used until the blockers below are fixed.'}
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
      <h1>Data quality check</h1>
      <RequireSession>{(id) => <QualityReport sessionId={id} />}</RequireSession>
    </div>
  );
}

QualityReport.propTypes = { sessionId: PropTypes.string.isRequired };
