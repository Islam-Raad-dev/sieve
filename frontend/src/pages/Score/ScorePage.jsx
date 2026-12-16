import PropTypes from 'prop-types';
import { useRef, useState } from 'react';
import { ApiError, api } from '../../api/client.js';
import { DataTable } from '../../components/DataTable.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

const MODEL_NAMES = {
  logistic_regression: 'Logistic Regression',
  random_forest: 'Random Forest',
  tabpfn: 'TabPFN',
  xgboost: 'XGBoost',
};
const IDLE = { busy: false, error: null, data: null };

function ScoreResults({ result }) {
  const calibrated = result.score_kind === 'calibrated_probability';
  const model = MODEL_NAMES[result.model_name];
  const isTabPFN = result.model_name === 'tabpfn';
  let units = '';
  if (result.model_name === 'random_forest') units = ' in class-1 probability units';
  if (result.model_name === 'logistic_regression' || result.model_name === 'xgboost') {
    units = ' in log-odds units';
  }

  return (
    <section aria-label="Scoring results">
      <p>
        {result.scored_count} leads ranked by {model || result.model_name} · {result.model_version}
      </p>
      <p className="notice">
        {calibrated
          ? 'Estimated conversion probabilities use saved calibration.'
          : 'Relative scores show the ranking only. They are not conversion probabilities.'}
      </p>
      <p className="muted">CSV data rows start at 1 after the header. Blank lines are skipped.</p>
      <DataTable
        columns={[
          { key: 'rank', label: 'Rank' },
          { key: 'row_index', label: 'CSV data row', render: (row) => row.row_index + 1 },
          {
            key: 'score',
            label: calibrated ? 'Estimated conversion probability' : 'Relative score',
            render: (row) =>
              calibrated ? `${(row.score * 100).toFixed(1)}%` : row.score.toFixed(3),
          },
          ...(isTabPFN
            ? []
            : [
                {
                  key: 'top_factors',
                  label: 'SHAP factors',
                  render: (row) => row.top_factors.join(', ') || 'No factors shown',
                },
              ]),
        ]}
        rows={result.leads}
      />
      {isTabPFN ? (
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
      ) : (
        <p className="muted">
          Factors describe the fitted base model{units}. Saved calibration is applied separately.
          These numbers describe how the model uses each feature. They do not show cause and effect.
        </p>
      )}
      {result.warnings.length > 0 ? (
        <ul className="findings" aria-label="Scoring findings">
          {result.warnings.map((finding) => (
            <li key={finding.id} className={`finding finding-${finding.severity.toLowerCase()}`}>
              <span className="badge">{finding.severity}</span>
              <strong>{finding.title}</strong>
              {finding.column ? <p className="finding-column">{finding.column}</p> : null}
              <p>{finding.message}</p>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

ScoreResults.propTypes = {
  result: PropTypes.shape({
    scored_count: PropTypes.number.isRequired,
    model_name: PropTypes.string.isRequired,
    model_version: PropTypes.string.isRequired,
    score_kind: PropTypes.string.isRequired,
    leads: PropTypes.arrayOf(PropTypes.object).isRequired,
    warnings: PropTypes.arrayOf(PropTypes.object).isRequired,
  }).isRequired,
};

function Score({ sessionId }) {
  const [file, setFile] = useState(null);
  const [state, setState] = useState(IDLE);
  const activeRequest = useRef(null);

  function chooseFile(event) {
    activeRequest.current = null;
    const next = event.target.files?.[0] ?? null;
    if (next && (!/\.csv$/i.test(next.name) || next.size === 0)) {
      event.target.value = '';
      setFile(null);
      setState({ ...IDLE, error: { message: 'Choose a non-empty CSV file.' } });
      return;
    }
    setFile(next);
    setState(IDLE);
  }

  async function submit(event) {
    event.preventDefault();
    if (!file || activeRequest.current) return;
    const request = {};
    activeRequest.current = request;
    setState({ ...IDLE, busy: true });
    try {
      const data = await api.score(sessionId, file);
      if (activeRequest.current !== request) return;
      if (data.session_id !== sessionId) {
        throw new ApiError(
          'BAD_RESPONSE',
          'The scoring result belongs to a different session.',
          200,
        );
      }
      setState({ ...IDLE, data });
    } catch (error) {
      if (activeRequest.current === request) setState({ ...IDLE, error });
    } finally {
      if (activeRequest.current === request) activeRequest.current = null;
    }
  }

  return (
    <>
      <form onSubmit={submit} className="upload-form score-upload">
        <span className="score-upload-icon" aria-hidden="true">
          ↑
        </span>
        <div>
          <strong>Upload a new-leads CSV</strong>
          <p>Choose a CSV with the same prediction features used during training.</p>
        </div>
        <label htmlFor="new-leads">CSV file</label>
        <input id="new-leads" type="file" accept=".csv,text/csv" onChange={chooseFile} />
        {file ? <span className="selected-file">{file.name}</span> : null}
        <button type="submit" disabled={!file || state.busy}>
          {state.busy ? 'Ranking leads…' : 'Rank leads'}
        </button>
      </form>
      {state.busy ? <LoadingState label="Scoring…" /> : null}
      {state.error ? <ErrorState error={state.error} /> : null}
      {!state.data && !state.busy && !state.error ? (
        <EmptyState title="Upload new leads to rank them." />
      ) : null}
      {state.data ? <ScoreResults result={state.data} /> : null}
    </>
  );
}

/** Step 7 (A4, T-027/T-028): score and rank new leads. */
export default function ScorePage() {
  return (
    <div>
      <PageHeading
        step="Step 7"
        title="Rank new leads"
        description="Score a new CSV using the selected model and review the ranked leads."
      />
      <RequireSession>{(id) => <Score key={id} sessionId={id} />}</RequireSession>
    </div>
  );
}

Score.propTypes = { sessionId: PropTypes.string.isRequired };
