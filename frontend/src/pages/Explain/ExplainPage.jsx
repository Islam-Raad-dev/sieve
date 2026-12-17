import PropTypes from 'prop-types';
import { useLayoutEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { ApiError, api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

const MODEL_NAMES = {
  logistic_regression: 'Logistic Regression',
  xgboost: 'XGBoost',
  random_forest: 'Random Forest',
};
const UNIT_NAMES = { log_odds: 'log-odds', class_1_probability: 'class-1 probability' };
const EMPTY_LOCAL = { busy: false, error: null, data: null };

function isExplanationUnavailable(error) {
  return error instanceof ApiError && error.code === 'EXPLANATION_UNAVAILABLE';
}

function ExplanationUnavailable() {
  return (
    <div role="status">
      <EmptyState title="SHAP explanations are not supported for this model in the current release.">
        <p>
          Lead scoring and ranking remain supported. You can review the model&apos;s evaluation
          metrics and calibration information on the <Link to="/models">Models page</Link>.
        </p>
        <p className="muted">
          Built with PriorLabs-TabPFN ·{' '}
          <a
            href="https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt"
            target="_blank"
            rel="noreferrer"
          >
            Prior Labs License v1.1
          </a>
        </p>
      </EmptyState>
    </div>
  );
}

/** Explain a 1-based position in the validation partition of the displayed run. */
function LocalView({ sessionId, context, activeRequest, onUnavailable }) {
  const [rowNumber, setRowNumber] = useState('1');
  const [state, setState] = useState(EMPTY_LOCAL);
  const count = context.validation_row_count;
  const unit = UNIT_NAMES[context.attribution_unit];

  useLayoutEffect(
    () => () => {
      activeRequest.current = null;
    },
    [activeRequest],
  );

  async function submit(event) {
    event.preventDefault();
    if (activeRequest.current) return;
    const position = Number(rowNumber);
    if (!Number.isInteger(position) || position < 1 || position > count) {
      setState({ ...EMPTY_LOCAL, error: { message: `Choose a whole number from 1 to ${count}.` } });
      return;
    }
    const rowIndex = position - 1;
    const request = {};
    activeRequest.current = request;
    setState({ ...EMPTY_LOCAL, busy: true });
    try {
      const data = await api.explainLocal(sessionId, rowIndex);
      if (activeRequest.current !== request) return;
      if (data.session_id !== sessionId || data.row_index !== rowIndex) {
        throw new Error('The local result belongs to a different session or row.');
      }
      if (data.context?.run_id !== context.run_id) {
        throw new Error('The selected run changed. Refresh the global explanation and try again.');
      }
      setState({ ...EMPTY_LOCAL, data });
    } catch (error) {
      if (activeRequest.current !== request) return;
      if (isExplanationUnavailable(error)) {
        onUnavailable();
      } else {
        setState({ ...EMPTY_LOCAL, error });
      }
    } finally {
      if (activeRequest.current === request) activeRequest.current = null;
    }
  }

  const local = state.data;
  return (
    <section className="report-panel" aria-labelledby="local-explanation">
      <h2 id="local-explanation">Explain a validation row</h2>
      <p>Choose row 1 to {count} in validation order. These numbers refer to the validation set.</p>
      <form className="model-toolbar" onSubmit={submit} noValidate>
        <label htmlFor="explain-row">Validation row</label>
        <input
          id="explain-row"
          type="number"
          min="1"
          max={count}
          step="1"
          value={rowNumber}
          onChange={(event) => {
            activeRequest.current = null;
            setRowNumber(event.target.value);
            setState(EMPTY_LOCAL);
          }}
        />
        <button type="submit" disabled={state.busy}>
          Explain row
        </button>
      </form>
      {state.busy ? <LoadingState label="Explaining validation row…" /> : null}
      {state.error ? <ErrorState error={state.error} /> : null}
      {local ? (
        <>
          <dl>
            <dt>SHAP base value ({unit})</dt>
            <dd>{local.base_value.toFixed(4)}</dd>
            <dt>Base model output ({unit})</dt>
            <dd>{local.base_model_output?.toFixed(4) ?? '—'}</dd>
            <dt>{local.calibrated_probability == null ? 'Relative score' : 'Raw class-1 score'}</dt>
            <dd>{local.score.toFixed(4)}</dd>
            {local.calibrated_probability != null ? (
              <>
                <dt>Estimated conversion probability</dt>
                <dd>{(local.calibrated_probability * 100).toFixed(1)}%</dd>
              </>
            ) : null}
          </dl>
          <p className="muted">
            The base value plus all feature contributions gives the base model output. The table
            shows up to ten features.{' '}
            {local.calibrated_probability == null
              ? 'The raw class-1 score is a relative ranking.'
              : 'Saved calibration is applied separately to the raw score.'}
          </p>
          <DataTable
            caption={`Contributions for validation row ${local.row_index + 1}`}
            columns={[
              { key: 'feature', label: 'Feature' },
              {
                key: 'contribution',
                label: `Signed contribution (${unit})`,
                render: (row) => `${row.contribution > 0 ? '+' : ''}${row.contribution.toFixed(4)}`,
              },
            ]}
            rows={local.contributions}
          />
          <p>{local.disclaimer}</p>
        </>
      ) : null}
    </section>
  );
}

LocalView.propTypes = {
  sessionId: PropTypes.string.isRequired,
  context: PropTypes.shape({
    run_id: PropTypes.string.isRequired,
    validation_row_count: PropTypes.number.isRequired,
    attribution_unit: PropTypes.string.isRequired,
  }).isRequired,
  activeRequest: PropTypes.shape({ current: PropTypes.object }).isRequired,
  onUnavailable: PropTypes.func.isRequired,
};

function Explain({ sessionId }) {
  const [localUnavailable, setLocalUnavailable] = useState(false);
  const activeLocalRequest = useRef(null);
  const result = useApi(
    localUnavailable
      ? null
      : async () => {
          const data = await api.explainGlobal(sessionId);
          if (data.session_id !== sessionId)
            throw new Error('The explanation belongs to another session.');
          return data;
        },
    [sessionId, localUnavailable],
  );

  if (localUnavailable || isExplanationUnavailable(result.error)) {
    return <ExplanationUnavailable />;
  }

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
              <p>
                {MODEL_NAMES[ex.model_name] ?? ex.model_name}
                {ex.context ? ` · ${ex.context.run_id}` : ''}
              </p>
              <p>{ex.disclaimer}</p>
            </div>
          </div>
          {ex.context ? (
            <p>
              Historical validation set · {ex.explained_row_count} of{' '}
              {ex.context.validation_row_count} rows explained ·{' '}
              {UNIT_NAMES[ex.context.attribution_unit]} ·{' '}
              {ex.context.provenance === 'persisted'
                ? 'Saved row order'
                : 'Stratified split replay'}
            </p>
          ) : null}
          {ex.plot ? <PlotlyChart figure={ex.plot} title="Global feature importance" /> : null}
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
          <button
            type="button"
            onClick={() => {
              activeLocalRequest.current = null;
              result.reload();
            }}
          >
            Refresh global explanation
          </button>
          {ex.context ? (
            <LocalView
              key={ex.context.run_id}
              sessionId={sessionId}
              context={ex.context}
              activeRequest={activeLocalRequest}
              onUnavailable={() => setLocalUnavailable(true)}
            />
          ) : null}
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
        description="Explore SHAP explanations for supported models. These explanations describe model behavior and cannot establish causation."
      />
      <RequireSession>{(id) => <Explain key={id} sessionId={id} />}</RequireSession>
    </div>
  );
}

Explain.propTypes = { sessionId: PropTypes.string.isRequired };
