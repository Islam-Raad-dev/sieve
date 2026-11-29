import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

const METRICS = [
  ['pr_auc', 'PR-AUC (recommended when converted leads are rare)'],
  ['precision_at_k', 'Precision@K (how many of the top K leads convert)'],
  ['roc_auc', 'ROC-AUC'],
  ['f1', 'F1-score'],
];

/** Step 2 (A1, T-011): target, prediction moment, primary metric, and K. */
function SetupForm({ sessionId }) {
  const [form, setForm] = useState({
    target_column: '',
    prediction_moment: '',
    primary_metric: 'pr_auc',
    k: '',
  });
  const [status, setStatus] = useState({ busy: false, error: null, saved: null });
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  async function save(event) {
    event.preventDefault();
    setStatus({ busy: true, error: null, saved: null });
    try {
      const saved = await api.putConfig(sessionId, {
        target_column: form.target_column,
        prediction_moment: form.prediction_moment,
        primary_metric: form.primary_metric,
        k: form.k ? Number(form.k) : null,
      });
      setStatus({ busy: false, error: null, saved });
    } catch (error) {
      setStatus({ busy: false, error, saved: null });
    }
  }

  return (
    <div className="workflow-content">
      <div className="workflow-aside">
        <span className="workflow-aside-icon" aria-hidden="true">
          ✦
        </span>
        <h2>Make the prediction useful</h2>
        <p>
          Define the conversion outcome and the moment your team needs the prediction. This helps
          keep training focused on information available at that point.
        </p>
        <div className="workflow-aside-note">
          <strong>Choose your success measure first</strong>
          <span>Models will be compared using the metric you select here.</span>
        </div>
      </div>
      <form onSubmit={save} className="form workflow-form">
        <div className="form-field">
          <label htmlFor="target">Which column says whether the lead converted?</label>
          <input id="target" required value={form.target_column} onChange={set('target_column')} />
        </div>
        <div className="form-field">
          <label htmlFor="moment">When will you use the prediction?</label>
          <textarea
            id="moment"
            required
            placeholder="e.g. after the lead is created, before the first sales call"
            value={form.prediction_moment}
            onChange={set('prediction_moment')}
          />
        </div>
        <div className="form-field">
          <label htmlFor="metric">Main measure of success (chosen before training)</label>
          <select id="metric" value={form.primary_metric} onChange={set('primary_metric')}>
            {METRICS.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </div>
        <div className="form-field">
          <label htmlFor="k">How many leads can your team contact? (K)</label>
          <input id="k" type="number" min="1" value={form.k} onChange={set('k')} />
          <small>Used for Precision@K reporting when that metric is selected.</small>
        </div>
        <div className="form-actions">
          <button type="submit" disabled={status.busy}>
            {status.busy ? 'Saving…' : 'Save setup'}
          </button>
          {status.saved ? (
            <p className="form-success" role="status">
              Setup saved.
            </p>
          ) : null}
        </div>
        {status.busy ? <LoadingState label="Saving…" /> : null}
        {status.error ? <ErrorState error={status.error} /> : null}
      </form>
    </div>
  );
}

export default function SetupPage() {
  return (
    <div>
      <PageHeading
        step="Step 2"
        title="Set up the prediction"
        description="Tell Sieve what a successful lead means and when you want to make the prediction."
      />
      <RequireSession>{(id) => <SetupForm sessionId={id} />}</RequireSession>
    </div>
  );
}

SetupForm.propTypes = { sessionId: PropTypes.string.isRequired };
