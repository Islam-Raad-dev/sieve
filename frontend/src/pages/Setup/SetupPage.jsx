import PropTypes from 'prop-types';
import { useState } from 'react';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

const METRICS = [
  ['pr_auc', 'PR-AUC (recommended when converted leads are rare)'],
  ['precision_at_k', 'Precision@K (how many of the top K leads convert)'],
  ['roc_auc', 'ROC-AUC'],
  ['f1', 'F1-score'],
];

/**
 * Saved settings this form does not show, kept when the same outcome is saved again because
 * PUT /config replaces the whole setup. A split column the user now uses elsewhere is dropped.
 * Accepted warnings are kept only while the outcome and prediction moment stay the same: a
 * leakage warning means something different otherwise (T-014).
 */
function hiddenSettings(form, saved) {
  if (!saved || saved.target_column !== form.target_column) return {};
  const used = [...form.confirmed_features, form.target_column];
  const keep = (column) => (column && !used.includes(column) ? column : null);
  const sameQuestion =
    saved.positive_label === form.positive_label.trim() &&
    saved.prediction_moment === form.prediction_moment;
  return {
    acknowledged_warnings: sameQuestion ? (saved.acknowledged_warnings ?? []) : [],
    group_column: keep(saved.group_column),
    time_column: keep(saved.time_column),
  };
}

/** Request body for PUT /config. `saved` is the setup saved earlier, if any. Exported for tests. */
export function toConfigRequest(form, saved = null) {
  return {
    ...hiddenSettings(form, saved),
    target_column: form.target_column,
    positive_label: form.positive_label.trim() ? form.positive_label.trim() : null,
    prediction_moment: form.prediction_moment,
    confirmed_features: form.confirmed_features.filter((c) => c !== form.target_column),
    personal_data_columns: form.personal_data_columns.filter((c) => c !== form.target_column),
    primary_metric: form.primary_metric,
    k: form.k ? Number(form.k) : null,
  };
}

/** Columns the quality report flags as personal data (FR-006). Exported for tests. */
export function piiColumns(report) {
  if (!report) return [];
  return report.findings.filter((f) => f.code === 'LIKELY_PII' && f.column).map((f) => f.column);
}

/**
 * Step 2 form (A1, T-011): target, positive label, prediction moment, personal-data review,
 * confirmed features, primary metric, and K. Column names come from the dataset and are shown
 * as plain text. Columns the quality report flags as personal data (`personal`) start marked
 * as personal data; the user confirms or corrects them, and marked columns are never model
 * inputs (T-013, FR-006). A setup saved earlier (`saved`) fills the form.
 */
function SetupForm({ sessionId, columns, personal, personalCheckFailed, saved }) {
  const [form, setForm] = useState({
    target_column: saved?.target_column ?? '',
    positive_label: saved?.positive_label ?? '',
    prediction_moment: saved?.prediction_moment ?? '',
    confirmed_features: saved?.confirmed_features ?? [],
    personal_data_columns: saved?.personal_data_columns ?? personal,
    primary_metric: saved?.primary_metric ?? 'pr_auc',
    k: saved?.k != null ? String(saved.k) : '',
  });
  const [status, setStatus] = useState({ busy: false, error: null, saved: null });
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const marked = form.personal_data_columns.filter((c) => c !== form.target_column);
  const features = columns.filter((c) => c !== form.target_column && !marked.includes(c));
  const reviewList = [...new Set([...personal, ...form.personal_data_columns])].filter(
    (c) => c !== form.target_column,
  );
  const markable = columns.filter((c) => c !== form.target_column && !marked.includes(c));

  function chooseTarget(event) {
    const target = event.target.value;
    // Every other column starts confirmed except personal data; the user adjusts the rest.
    setForm((f) => ({
      ...f,
      target_column: target,
      positive_label: '',
      confirmed_features: target
        ? columns.filter((c) => c !== target && !f.personal_data_columns.includes(c))
        : [],
    }));
  }

  /** Mark or unmark a column as personal data. Marked columns leave the model inputs. */
  function setPersonal(column, isPersonal) {
    setForm((f) => ({
      ...f,
      personal_data_columns: isPersonal
        ? [...f.personal_data_columns.filter((c) => c !== column), column]
        : f.personal_data_columns.filter((c) => c !== column),
      confirmed_features: isPersonal
        ? f.confirmed_features.filter((c) => c !== column)
        : f.target_column && !f.confirmed_features.includes(column)
          ? [...f.confirmed_features, column]
          : f.confirmed_features,
    }));
  }

  function toggleFeature(column) {
    setForm((f) => ({
      ...f,
      confirmed_features: f.confirmed_features.includes(column)
        ? f.confirmed_features.filter((c) => c !== column)
        : [...f.confirmed_features, column],
    }));
  }

  async function save(event) {
    event.preventDefault();
    setStatus({ busy: true, error: null, saved: null });
    try {
      const result = await api.putConfig(sessionId, toConfigRequest(form, saved));
      setStatus({ busy: false, error: null, saved: result });
    } catch (error) {
      setStatus({ busy: false, error, saved: null });
    }
  }

  const needsK = form.primary_metric === 'precision_at_k';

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
          <select id="target" required value={form.target_column} onChange={chooseTarget}>
            <option value="">Choose a column</option>
            {columns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
        <div className="form-field">
          <label htmlFor="positive">Which value means &quot;converted&quot;?</label>
          <input
            id="positive"
            value={form.positive_label}
            onChange={set('positive_label')}
            placeholder="e.g. yes, won, converted"
          />
          <small>Leave empty if the column holds 1/0 or true/false.</small>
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
        <fieldset className="form-field feature-picker personal-review">
          <legend>Which columns hold personal data?</legend>
          {reviewList.length ? (
            <small>
              Sieve thinks these columns hold personal data. Personal data is never used by the
              model. Untick any that are not personal data.
            </small>
          ) : (
            <small>
              Sieve found no personal data. If a column holds names, emails, phone numbers, or
              notes, mark it below.
            </small>
          )}
          {personalCheckFailed ? (
            <small role="alert">
              Sieve could not check for personal data. Mark names, emails, phone numbers, and notes
              yourself.
            </small>
          ) : null}
          {reviewList.length ? (
            <div className="feature-options">
              {reviewList.map((c) => (
                <label key={c} className="feature-option">
                  <input
                    type="checkbox"
                    checked={marked.includes(c)}
                    onChange={(e) => setPersonal(c, e.target.checked)}
                  />{' '}
                  {c}
                  {personal.includes(c) ? null : <span className="muted"> (marked by you)</span>}
                </label>
              ))}
            </div>
          ) : null}
          <label htmlFor="mark-personal">Mark another column as personal data</label>
          <select
            id="mark-personal"
            value=""
            onChange={(e) => e.target.value && setPersonal(e.target.value, true)}
          >
            <option value="">Choose a column</option>
            {markable.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </fieldset>
        <fieldset className="form-field feature-picker">
          <legend>Which columns may the model use?</legend>
          {form.target_column ? (
            <>
              <small>
                Untick columns that are not known yet at the prediction moment, or that are only
                IDs.
              </small>
              <div className="feature-options">
                {features.map((c) => (
                  <label key={c} className="feature-option">
                    <input
                      type="checkbox"
                      checked={form.confirmed_features.includes(c)}
                      onChange={() => toggleFeature(c)}
                    />{' '}
                    {c}
                  </label>
                ))}
              </div>
              <small>
                {form.confirmed_features.length} of {features.length} columns selected.
                {marked.length
                  ? ` ${marked.length} personal-data ${marked.length === 1 ? 'column is' : 'columns are'} left out.`
                  : null}
              </small>
            </>
          ) : (
            <small>Choose the outcome column first.</small>
          )}
        </fieldset>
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
          <input
            id="k"
            type="number"
            min="1"
            required={needsK}
            value={form.k}
            onChange={set('k')}
          />
          <small>{needsK ? 'Required for Precision@K.' : 'Used for Precision@K reporting.'}</small>
        </div>
        <div className="form-actions">
          <button type="submit" disabled={status.busy}>
            {status.busy ? 'Saving…' : 'Save setup'}
          </button>
          {status.saved ? (
            <p className="form-success" role="status">
              Setup saved: &quot;{status.saved.positive_label}&quot; in {status.saved.target_column}{' '}
              counts as converted, {status.saved.confirmed_features.length} columns confirmed,{' '}
              {status.saved.personal_data_columns?.length ?? 0} marked as personal data.{' '}
              <Link to="/quality">Check data quality</Link>
            </p>
          ) : null}
        </div>
        {status.busy ? <LoadingState label="Saving…" /> : null}
        {status.error ? <ErrorState error={status.error} /> : null}
      </form>
    </div>
  );
}

SetupForm.propTypes = {
  sessionId: PropTypes.string.isRequired,
  columns: PropTypes.arrayOf(PropTypes.string).isRequired,
  personal: PropTypes.arrayOf(PropTypes.string).isRequired,
  personalCheckFailed: PropTypes.bool,
  saved: PropTypes.object,
};

function SetupLoader({ sessionId }) {
  const session = useApi(() => api.getSession(sessionId), [sessionId]);
  // The quality report flags personal-data columns; if it fails, the form still works.
  const quality = useApi(() => api.getQuality(sessionId), [sessionId]);
  if (quality.loading) return <LoadingState label="Checking for personal data" />;
  return (
    <ApiStates result={session}>
      {(data) => (
        <SetupForm
          sessionId={sessionId}
          columns={data.inspection.column_info.map((c) => c.name)}
          personal={piiColumns(quality.data)}
          personalCheckFailed={Boolean(quality.error)}
          saved={data.config ?? null}
        />
      )}
    </ApiStates>
  );
}

SetupLoader.propTypes = { sessionId: PropTypes.string.isRequired };

export default function SetupPage() {
  return (
    <div>
      <PageHeading
        step="Step 2"
        title="Set up the prediction"
        description="Tell Sieve what a successful lead means and when you want to make the prediction."
      />
      <RequireSession>{(id) => <SetupLoader sessionId={id} />}</RequireSession>
    </div>
  );
}
