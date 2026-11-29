import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

function Explain({ sessionId }) {
  const result = useApi(() => api.explainGlobal(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(ex) => (
        <>
          <div className="explain-intro">
            <span className="explain-intro-icon" aria-hidden="true">
              ✦
            </span>
            <div>
              <strong>How the selected model behaves</strong>
              <p>{ex.disclaimer}</p>
            </div>
          </div>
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
      <PageHeading
        step="Step 6"
        title="Understand the model"
        description="See which features the selected model relied on most. This is not a causal explanation."
      />
      <RequireSession>{(id) => <Explain sessionId={id} />}</RequireSession>
    </div>
  );
}

Explain.propTypes = { sessionId: PropTypes.string.isRequired };
