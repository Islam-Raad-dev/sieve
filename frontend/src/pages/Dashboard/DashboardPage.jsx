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
      <section className="dashboard-card dashboard-card-quality">
        <div className="dashboard-card-heading">
          <span className="dashboard-card-icon" aria-hidden="true">
            ✓
          </span>
          <h2>Data quality</h2>
        </div>
        <ApiStates result={quality}>
          {(report) => {
            const warnings = report.findings.filter(
              (finding) => finding.severity === 'WARNING',
            ).length;
            return (
              <>
                <p className="dashboard-card-status">
                  {report.can_continue ? 'Ready to continue' : 'Blocked'}
                </p>
                <p className="dashboard-card-detail">
                  {warnings} warning{warnings === 1 ? '' : 's'} need review
                </p>
                <Link className="dashboard-card-link" to="/quality">
                  Review findings <span aria-hidden="true">→</span>
                </Link>
              </>
            );
          }}
        </ApiStates>
      </section>

      <section className="dashboard-card dashboard-card-model">
        <div className="dashboard-card-heading">
          <span className="dashboard-card-icon" aria-hidden="true">
            ◆
          </span>
          <h2>Models</h2>
        </div>
        <ApiStates result={models}>
          {(comparison) => (
            <>
              <p className="dashboard-card-status">
                {comparison.selected_model || 'Not selected yet'}
              </p>
              <p className="dashboard-card-detail">
                Primary metric: <strong>{comparison.primary_metric}</strong>
              </p>
              <Link className="dashboard-card-link" to="/models">
                View comparison <span aria-hidden="true">→</span>
              </Link>
            </>
          )}
        </ApiStates>
      </section>

      <section className="dashboard-card dashboard-card-features">
        <div className="dashboard-card-heading">
          <span className="dashboard-card-icon" aria-hidden="true">
            ↗
          </span>
          <h2>Important features</h2>
        </div>
        <ApiStates result={explanations}>
          {(explanation) => (
            <>
              <ol className="dashboard-feature-list">
                {explanation.features.slice(0, 3).map((feature, index) => (
                  <li key={feature.feature}>
                    <span>{index + 1}</span>
                    {feature.feature}
                  </li>
                ))}
              </ol>
              <p className="dashboard-disclaimer">Model behavior, not cause and effect.</p>
              <Link className="dashboard-card-link" to="/explain">
                See explanations <span aria-hidden="true">→</span>
              </Link>
            </>
          )}
        </ApiStates>
      </section>

      <section className="dashboard-card dashboard-card-ranking">
        <div className="dashboard-card-heading">
          <span className="dashboard-card-icon" aria-hidden="true">
            ≡
          </span>
          <h2>New-lead ranking</h2>
        </div>
        <p className="dashboard-card-status">Ready for new leads</p>
        <p className="dashboard-card-detail">Upload a CSV to create a ranked list.</p>
        <Link className="dashboard-card-link" to="/score">
          Rank new leads <span aria-hidden="true">→</span>
        </Link>
      </section>
    </div>
  );
}

SessionSummary.propTypes = { sessionId: PropTypes.string.isRequired };

/** Dashboard (A6, T-033): overview, quality, models, features, ranking, and warnings. */
export default function DashboardPage() {
  const health = useApi(() => api.health(), []);
  return (
    <div className="dashboard-page">
      <div className="dashboard-header">
        <div>
          <p className="dashboard-eyebrow">Workspace overview</p>
          <h1>Sieve dashboard</h1>
        </div>
        <ApiStates result={health}>
          {(h) => (
            <div className="dashboard-system-status">
              <span className="dashboard-status-dot" aria-hidden="true" />
              <span>
                <strong>System {h.status}</strong>
                <small>Backend v{h.version}</small>
              </span>
            </div>
          )}
        </ApiStates>
      </div>

      <RequireSession>{(sessionId) => <SessionSummary sessionId={sessionId} />}</RequireSession>

      <section className="dashboard-workflow">
        <div className="dashboard-section-heading">
          <div>
            <p className="dashboard-eyebrow">Next steps</p>
            <h2>Workflow</h2>
          </div>
        </div>
        <div className="dashboard-workflow-grid">
          {WORKFLOW.map((step, index) => (
            <Link className="dashboard-workflow-link" key={step.path} to={step.path}>
              <span>{index + 1}</span>
              <strong>{step.label.replace(/^\d+\. /, '')}</strong>
              <b aria-hidden="true">→</b>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
