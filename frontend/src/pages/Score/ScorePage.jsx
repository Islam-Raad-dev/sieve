import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { DataTable } from '../../components/DataTable.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

function Score({ sessionId }) {
  const [file, setFile] = useState(null);
  const [state, setState] = useState({ busy: false, error: null, data: null });

  async function submit(event) {
    event.preventDefault();
    if (!file) return;
    setState({ busy: true, error: null, data: null });
    try {
      setState({ busy: false, error: null, data: await api.score(sessionId, file) });
    } catch (error) {
      setState({ busy: false, error, data: null });
    }
  }

  const result = state.data;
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
        <input
          id="new-leads"
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
        />
        {file ? <span className="selected-file">{file.name}</span> : null}
        <button type="submit" disabled={!file || state.busy}>
          {state.busy ? 'Ranking leads…' : 'Rank leads'}
        </button>
      </form>
      {state.busy ? <LoadingState label="Scoring…" /> : null}
      {state.error ? <ErrorState error={state.error} /> : null}
      {!result && !state.busy && !state.error ? (
        <EmptyState title="Upload new leads to rank them." />
      ) : null}
      {result ? (
        <>
          <p className="notice">
            {result.score_kind === 'relative_score'
              ? 'Scores rank leads against each other. They are not conversion probabilities.'
              : 'Scores are calibrated estimates, not guarantees that a lead will convert.'}
          </p>
          <DataTable
            columns={[
              { key: 'rank', label: 'Rank' },
              { key: 'row_index', label: 'Row' },
              { key: 'score', label: 'Score', render: (r) => r.score.toFixed(2) },
              {
                key: 'top_factors',
                label: 'Main factors',
                render: (r) => r.top_factors.join(', '),
              },
            ]}
            rows={result.leads}
          />
        </>
      ) : null}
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
      <RequireSession>{(id) => <Score sessionId={id} />}</RequireSession>
    </div>
  );
}

Score.propTypes = { sessionId: PropTypes.string.isRequired };
