import PropTypes from 'prop-types';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

function Eda({ sessionId }) {
  const result = useApi(() => api.getEda(sessionId), [sessionId]);
  if (result.error?.code === 'VALIDATION_ERROR') {
    return (
      <div className="state state-empty" role="status">
        <p>{result.error.message}</p>
        <p>
          Complete <Link to="/setup">Setup</Link> first so Sieve knows your target column and
          leakage-safe training cohort.
        </p>
      </div>
    );
  }
  return (
    <ApiStates result={result}>
      {(eda) => {
        const distEntries = Object.entries(eda.target_distribution || {});
        const cohortRows = eda.analyzed_cohort?.rows;
        return (
          <>
            <section className="eda-summary">
              <div>
                <p className="summary-label">Historical conversion rate</p>
                <p className="big-number">{(eda.conversion_rate * 100).toFixed(1)}%</p>
                {typeof cohortRows === 'number' ? (
                  <p className="muted">Analyzed training cohort: {cohortRows} leads</p>
                ) : null}
                {distEntries.length ? (
                  <p className="muted">
                    Target distribution:{' '}
                    {distEntries.map(([label, count]) => `${label}: ${count}`).join(' · ')}
                  </p>
                ) : null}
              </div>
              <p className="eda-summary-note">
                Descriptive patterns from your historical training cohort. These patterns do not
                imply cause and effect.
              </p>
            </section>
            <section className="eda-insights">
              <h2>What stands out</h2>
              <ul>
                {eda.insights.map((text, i) => (
                  <li key={i}>
                    <span aria-hidden="true">↗</span>
                    {text}
                  </li>
                ))}
              </ul>
            </section>
            {eda.limitations?.length ? (
              <section className="report-panel" aria-label="Exploration limitations">
                <h2>Notes &amp; limitations</h2>
                <ul>
                  {eda.limitations.map((text, i) => (
                    <li key={i}>{text}</li>
                  ))}
                </ul>
              </section>
            ) : null}
            <section className="eda-charts" aria-label="Exploration charts">
              {eda.charts.map((c) => (
                <PlotlyChart key={c.id} figure={c.plotly} title={c.title} />
              ))}
            </section>
          </>
        );
      }}
    </ApiStates>
  );
}

/** Step 4 (A2, T-017/T-018): conversion patterns. Patterns, not causes. */
export default function EdaPage() {
  return (
    <div>
      <PageHeading
        step="Step 4"
        title="Explore conversion patterns"
        description="Understand what your historical lead data shows before comparing models."
      />
      <RequireSession>{(id) => <Eda sessionId={id} />}</RequireSession>
    </div>
  );
}

Eda.propTypes = { sessionId: PropTypes.string.isRequired };
