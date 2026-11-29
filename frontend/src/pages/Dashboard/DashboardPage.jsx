import PropTypes from 'prop-types';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { ApiStates } from '../../components/StateViews.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { WORKFLOW } from '../../app/routes.js';

function SessionSummary({ sessionId }) {
  const quality = useApi(() => api.getQuality(sessionId), [sessionId]);
  const models = useApi(() => api.getModels(sessionId), [sessionId]);
  const explanations = useApi(() => api.explainGlobal(sessionId), [sessionId]);

  return (
    <div className="dashboard-grid">
      <section>
        <h2>Data quality</h2>
        <ApiStates result={quality}>
          {(report) => (
            <>
              <p>
                {report.can_continue ? 'Can continue after review.' : 'Blocked: fix the findings.'}
              </p>
              <p>
                {report.findings.filter((finding) => finding.severity === 'WARNING').length}{' '}
                warning(s)
              </p>
              <Link to="/quality">Review findings</Link>
            </>
          )}
        </ApiStates>
      </section>

      <section>
        <h2>Models</h2>
        <ApiStates result={models}>
          {(comparison) => (
            <>
              <p>
                Selected model: <strong>{comparison.selected_model || 'not selected yet'}</strong>
              </p>
              <p>Primary metric: {comparison.primary_metric}</p>
              <Link to="/models">View comparison</Link>
            </>
          )}
        </ApiStates>
      </section>

      <section>
        <h2>Important features</h2>
        <ApiStates result={explanations}>
          {(explanation) => (
            <>
              <p>{explanation.disclaimer}</p>
              <ol>
                {explanation.features.slice(0, 3).map((feature) => (
                  <li key={feature.feature}>{feature.feature}</li>
                ))}
              </ol>
              <Link to="/explain">See explanations</Link>
            </>
          )}
        </ApiStates>
      </section>

      <section>
        <h2>New-lead ranking</h2>
        <p>Upload a file of new leads to create a ranked list.</p>
        <Link to="/score">Rank new leads</Link>
      </section>
    </div>
  );
}

SessionSummary.propTypes = { sessionId: PropTypes.string.isRequired };

/** Dashboard (A6, T-033): overview, quality, models, features, ranking, and warnings. */
export default function DashboardPage() {
  const health = useApi(() => api.health(), []);
  return (
    <div>
      <h1>Sieve dashboard</h1>
      <ApiStates result={health}>
        {(h) => (
          <ul className="status-list">
            <li>
              Backend: {h.status} (v{h.version})
            </li>
            <li>
              Chat assistant: {h.llm.available ? 'available' : `unavailable: ${h.llm.reason}`}
            </li>
            <li>TabPFN: {h.tabpfn.available ? 'available' : `unavailable: ${h.tabpfn.reason}`}</li>
          </ul>
        )}
      </ApiStates>

      <RequireSession>{(sessionId) => <SessionSummary sessionId={sessionId} />}</RequireSession>

      <h2>Workflow</h2>
      <ol>
        {WORKFLOW.map((step) => (
          <li key={step.path}>
            <Link to={step.path}>{step.label}</Link>
          </li>
        ))}
      </ol>
    </div>
  );
}
