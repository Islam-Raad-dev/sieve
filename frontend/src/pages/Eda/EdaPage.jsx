import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, EmptyState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

export function formatHistoricalConversionRate(eda) {
  if (eda.analysis_status !== 'available' || eda.conversion_rate == null) {
    return 'Not available';
  }
  return `${(eda.conversion_rate * 100).toFixed(1)}%`;
}

export function Eda({ sessionId }) {
  const result = useApi(() => api.getEda(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(eda) => (
        <>
          <section className="eda-summary">
            <div>
              <p className="summary-label">Historical conversion rate</p>
              <p className="big-number">{formatHistoricalConversionRate(eda)}</p>
            </div>
            <p className="eda-summary-note">
              Descriptive patterns from your historical leads. These patterns do not imply cause and
              effect.
            </p>
          </section>
          {eda.analysis_status !== 'available' && eda.limitations?.length > 0 ? (
            <section className="eda-summary">
              <h2>Why this view is limited</h2>
              <ul>
                {eda.limitations.map((text) => (
                  <li key={text}>{text}</li>
                ))}
              </ul>
            </section>
          ) : null}
          {eda.analysis_status === 'available' ? (
            <>
              {eda.insights.length > 0 ? (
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
              ) : null}
              {eda.charts.length > 0 ? (
                <section className="eda-charts" aria-label="Exploration charts">
                  {eda.charts.map((c) => (
                    <PlotlyChart key={c.id} figure={c.plotly} title={c.title} />
                  ))}
                </section>
              ) : (
                <EmptyState title="No charts are available for this analysis." />
              )}
            </>
          ) : (
            <EmptyState title="Statistics and charts are not released for this analysis." />
          )}
        </>
      )}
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
        description="Explore descriptive patterns from the saved training rows. Availability depends on the analysis and disclosure policy."
      />
      <RequireSession>{(id) => <Eda sessionId={id} />}</RequireSession>
    </div>
  );
}

Eda.propTypes = { sessionId: PropTypes.string.isRequired };
