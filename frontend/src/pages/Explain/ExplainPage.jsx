import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';

function Explain({ sessionId }) {
  const result = useApi(() => api.explainGlobal(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(ex) => (
        <>
          <p className="notice">{ex.disclaimer}</p>
          <DataTable
            caption={`What ${ex.model_name} relies on most (${ex.method})`}
            columns={[
              { key: 'feature', label: 'Feature' },
              {
                key: 'mean_abs_contribution',
                label: 'Average influence',
                render: (r) => r.mean_abs_contribution.toFixed(3),
              },
            ]}
            rows={ex.features}
          />
        </>
      )}
    </ApiStates>
  );
}

/** Step 6 (A4, T-025/T-026): global and local explanations. Not causal. */
export default function ExplainPage() {
  return (
    <div>
      <h1>Why the model ranks leads this way</h1>
      <RequireSession>{(id) => <Explain sessionId={id} />}</RequireSession>
    </div>
  );
}

Explain.propTypes = { sessionId: PropTypes.string.isRequired };
