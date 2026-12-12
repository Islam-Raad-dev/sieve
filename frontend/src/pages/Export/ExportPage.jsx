import PropTypes from 'prop-types';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

function download(report) {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `sieve-report-${report.session_id.slice(0, 8)}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function Export({ sessionId }) {
  const result = useApi(() => api.exportReport(sessionId), [sessionId]);
  return (
    <ApiStates result={result}>
      {(report) => {
        const comparison = report.model_comparison;
        const selected = comparison?.models?.find(
          (m) => m.model_name === comparison.selected_model,
        );
        const explanation = report.global_explanation;
        const scoring = report.scoring_summary;
        return (
          <>
            <div className="report-summary">
              <span className="report-summary-icon" aria-hidden="true">
                ▤
              </span>
              <div>
                <p className="summary-label">Report overview</p>
                <p>{report.summary}</p>
              </div>
            </div>
            <div className="report-grid">
              {comparison ? (
                <section className="report-panel">
                  <h2>Model comparison &amp; calibration</h2>
                  <p>
                    Selected model: <strong>{comparison.selected_model || 'None'}</strong> (
                    {comparison.selection_basis})
                  </p>
                  {selected ? (
                    <p className="muted">
                      Calibration:{' '}
                      {selected.calibrated
                        ? `Calibrated (${selected.calibration?.chosen_method || 'calibrated'})`
                        : 'Uncalibrated relative ranking'}
                    </p>
                  ) : null}
                  {selected?.test_metrics?.pr_auc != null ? (
                    <p className="muted">
                      Holdout PR-AUC: {selected.test_metrics.pr_auc.toFixed(3)} · Brier:{' '}
                      {selected.test_metrics.brier != null
                        ? selected.test_metrics.brier.toFixed(3)
                        : '—'}
                    </p>
                  ) : null}
                </section>
              ) : null}
              {explanation ? (
                <section className="report-panel">
                  <h2>Top model features ({explanation.method})</h2>
                  <ul>
                    {explanation.features.slice(0, 5).map((item) => (
                      <li key={item.feature}>
                        {item.feature}: {item.mean_abs_contribution.toFixed(3)}
                      </li>
                    ))}
                  </ul>
                  <p className="muted">{explanation.disclaimer}</p>
                </section>
              ) : null}
              {scoring ? (
                <section className="report-panel">
                  <h2>Latest lead scoring</h2>
                  <p>
                    Scored <strong>{scoring.scored_count}</strong> leads using {scoring.model_name}{' '}
                    (
                    {scoring.score_kind === 'calibrated_probability'
                      ? 'calibrated probability'
                      : 'relative score'}
                    ).
                  </p>
                  {scoring.warning_count > 0 ? (
                    <p className="muted">Scoring warnings recorded: {scoring.warning_count}</p>
                  ) : null}
                </section>
              ) : null}
              <section className="report-panel">
                <h2>Limitations</h2>
                {report.limitations.length ? (
                  <ul>
                    {report.limitations.map((l, i) => (
                      <li key={i}>{l}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted">No limitations recorded.</p>
                )}
              </section>
              <section className="report-panel">
                <h2>Your overrides</h2>
                {report.user_overrides.length ? (
                  <ul>
                    {report.user_overrides.map((o, i) => (
                      <li key={i}>{o}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted">No warning overrides recorded.</p>
                )}
              </section>
            </div>
            <div className="report-actions">
              <button type="button" onClick={() => download(report)}>
                Download report
              </button>
            </div>
          </>
        );
      }}
    </ApiStates>
  );
}

/** Step 8 (A6, T-034): exportable report incl. warnings, overrides, limitations. */
export default function ExportPage() {
  return (
    <div>
      <PageHeading
        step="Step 8"
        title="Export your report"
        description="Review the summary and limitations, then download a portable report of this analysis."
      />
      <RequireSession>{(id) => <Export sessionId={id} />}</RequireSession>
    </div>
  );
}

Export.propTypes = { sessionId: PropTypes.string.isRequired };
