import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, ErrorState, LoadingState } from '../../components/StateViews.jsx';

function LocalExplain({ sessionId }) {
  const [rowInput, setRowInput] = useState('0');
  const [local, setLocal] = useState({ busy: false, error: null, data: null });

  async function inspectLead(event) {
    event.preventDefault();
    const parsed = Number.parseInt(rowInput, 10);
    if (!Number.isInteger(parsed) || parsed < 0) {
      setLocal({
        busy: false,
        error: { code: 'VALIDATION_ERROR', message: 'Enter a row index of 0 or greater.' },
        data: null,
      });
      return;
    }
    setLocal({ busy: true, error: null, data: null });
    try {
      const data = await api.explainLocal(sessionId, parsed);
      setLocal({ busy: false, error: null, data });
    } catch (error) {
      setLocal({ busy: false, error, data: null });
    }
  }

  const item = local.data;
  return (
    <section
      className="report-panel"
      aria-label="Single lead explanation"
      style={{ marginTop: '1.5rem' }}
    >
      <h2>Explain one validation lead</h2>
      <p className="muted">
        Enter a zero-based validation row index to inspect how each feature pushed that lead&apos;s
        score up or down.
      </p>
      <form
        onSubmit={inspectLead}
        style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-end', flexWrap: 'wrap' }}
      >
        <div>
          <label htmlFor="local-row-index">Validation row index</label>
          <input
            id="local-row-index"
            type="number"
            min="0"
            step="1"
            value={rowInput}
            onChange={(e) => setRowInput(e.target.value)}
            disabled={local.busy}
          />
        </div>
        <button type="submit" disabled={local.busy}>
          {local.busy ? 'Explaining…' : 'Explain lead'}
        </button>
      </form>
      {local.busy ? <LoadingState label="Computing local explanation…" /> : null}
      {local.error ? <ErrorState error={local.error} /> : null}
      {item ? (
        <div style={{ marginTop: '1rem' }}>
          <p className="muted">
            Model: <strong>{item.model_name}</strong> · Row <strong>{item.row_index}</strong> ·
            Score: <strong>{item.score.toFixed(3)}</strong> · Base value:{' '}
            <strong>{item.base_value.toFixed(3)}</strong>
          </p>
          <p className="notice">{item.disclaimer}</p>
          <DataTable
            caption={`Top feature contributions for row ${item.row_index}`}
            columns={[
              { key: 'feature', label: 'Feature' },
              {
                key: 'value',
                label: 'Value',
                render: (r) => (r.value === null || r.value === undefined ? '—' : String(r.value)),
              },
              {
                key: 'contribution',
                label: 'Contribution',
                render: (r) =>
                  `${r.contribution >= 0 ? '+' : ''}${Number(r.contribution).toFixed(4)}`,
              },
            ]}
            rows={item.contributions}
          />
        </div>
      ) : null}
    </section>
  );
}

LocalExplain.propTypes = { sessionId: PropTypes.string.isRequired };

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
          {ex.plot ? (
            <div style={{ marginBottom: '1.25rem' }}>
              <PlotlyChart
                figure={ex.plot}
                title={`Global feature influence (${ex.model_name}, ${ex.method})`}
              />
            </div>
          ) : null}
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
          <LocalExplain sessionId={sessionId} />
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
