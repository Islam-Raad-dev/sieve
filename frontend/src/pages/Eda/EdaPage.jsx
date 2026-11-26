import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';

function Eda({ sessionId }) {
  const result = useApi(() => api.getEda(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(eda) => (
        <>
          <p className="big-number">
            {(eda.conversion_rate * 100).toFixed(1)}% of historical leads converted
          </p>
          <ul>
            {eda.insights.map((text, i) => (
              <li key={i}>{text}</li>
            ))}
          </ul>
          {eda.charts.map((c) => (
            <PlotlyChart key={c.id} figure={c.plotly} title={c.title} />
          ))}
        </>
      )}
    </ApiStates>
  );
}

/** Step 4 (A2, T-017/T-018): conversion patterns. Patterns, not causes. */
export default function EdaPage() {
  return (
    <div>
      <h1>Explore conversion patterns</h1>
      <RequireSession>{(id) => <Eda sessionId={id} />}</RequireSession>
    </div>
  );
}

Eda.propTypes = { sessionId: PropTypes.string.isRequired };
