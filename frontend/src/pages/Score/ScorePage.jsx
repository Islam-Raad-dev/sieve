import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { DataTable } from '../../components/DataTable.jsx';
import { FindingList } from '../../components/FindingList.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';

function csvCell(value) {
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadRankedCsv(result) {
  const header = ['rank', 'row_index', 'score', 'score_kind', 'top_factors'];
  const lines = [
    header.join(','),
    ...result.leads.map((lead) =>
      [
        lead.rank,
        lead.row_index,
        lead.score.toFixed(6),
        result.score_kind,
        (lead.top_factors || []).join('; '),
      ]
        .map(csvCell)
        .join(','),
    ),
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `sieve-ranked-leads-${result.model_name}.csv`;
  anchor.click();
  URL.revokeObjectURL(url);
}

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
          <p className="muted">
            Model: <strong>{result.model_name}</strong> ({result.model_version}) · Scored{' '}
            <strong>{result.scored_count}</strong> leads · Score type:{' '}
            <strong>
              {result.score_kind === 'calibrated_probability'
                ? 'Calibrated probability'
                : 'Relative ranking'}
            </strong>
          </p>
          <p className="notice">
            {result.score_kind === 'relative_score'
              ? 'Scores rank leads against each other. They are not conversion probabilities.'
              : 'Scores are calibrated estimates, not guarantees that a lead will convert.'}
          </p>
          {Array.isArray(result.warnings) && result.warnings.length > 0 ? (
            <section aria-label="Scoring warnings" style={{ marginBottom: '1rem' }}>
              <h2>Scoring notices</h2>
              <FindingList findings={result.warnings} />
            </section>
          ) : null}
          <div style={{ marginBottom: '0.75rem' }}>
            <button type="button" onClick={() => downloadRankedCsv(result)}>
              Download ranked CSV
            </button>
          </div>
          <DataTable
            columns={[
              { key: 'rank', label: 'Rank' },
              { key: 'row_index', label: 'Row' },
              { key: 'score', label: 'Score', render: (r) => r.score.toFixed(3) },
              {
                key: 'top_factors',
                label: 'Main factors',
                render: (r) => (r.top_factors || []).join(', '),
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
