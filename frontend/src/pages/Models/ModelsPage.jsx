import PropTypes from 'prop-types';
import { useEffect, useState } from 'react';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';

const MODEL_OPTIONS = [
  { id: 'logistic_regression', label: 'Logistic Regression' },
  { id: 'xgboost', label: 'XGBoost' },
  { id: 'tabpfn', label: 'TabPFN (experimental)' },
];

const ACTIVE_JOB_STATUSES = new Set(['QUEUED', 'RUNNING']);

const fmt = (v) => (typeof v === 'number' ? v.toFixed(3) : null);
const fmtSeconds = (v) => (typeof v === 'number' ? `${v.toFixed(2)}s` : null);

function scoreTypeLabel(model) {
  if (model.status !== 'ok') return null;
  return model.calibrated ? 'Calibrated probability' : 'Relative ranking';
}

function modelNote(model) {
  if (model.reason) return model.reason;
  if (Array.isArray(model.limitations) && model.limitations.length > 0) {
    return model.limitations.join(' ');
  }
  return null;
}

function Models({ sessionId, pollIntervalMs }) {
  const result = useApi(() => api.getModels(sessionId), [sessionId]);
  const { reload } = result;
  const [selectedModels, setSelectedModels] = useState(['logistic_regression', 'xgboost']);
  const [job, setJob] = useState({ busy: false, error: null, data: null });

  const jobId = job.data?.job_id ?? null;
  const jobStatus = job.data?.status ?? null;
  const isPolling = Boolean(jobId && ACTIVE_JOB_STATUSES.has(jobStatus) && !job.error);

  useEffect(() => {
    setJob({ busy: false, error: null, data: null });
  }, [sessionId]);

  useEffect(() => {
    if (!isPolling || !jobId) return undefined;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const updated = await api.getJob(sessionId, jobId);
        if (cancelled) return;
        setJob({ busy: false, error: null, data: updated });
        if (updated.status === 'SUCCEEDED') {
          reload();
        }
      } catch (error) {
        if (!cancelled) {
          setJob((prev) => ({ busy: false, error, data: prev.data }));
        }
      }
    }, pollIntervalMs);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [isPolling, job.data, jobId, pollIntervalMs, reload, sessionId]);

  function toggleModel(modelId) {
    setSelectedModels((prev) =>
      prev.includes(modelId) ? prev.filter((id) => id !== modelId) : [...prev, modelId],
    );
  }

  async function train() {
    if (selectedModels.length === 0) return;
    setJob({ busy: true, error: null, data: null });
    try {
      const started = await api.train(sessionId, { models: selectedModels });
      setJob({ busy: false, error: null, data: started });
      if (started.status === 'SUCCEEDED') {
        result.reload();
      }
    } catch (error) {
      setJob({ busy: false, error, data: null });
    }
  }

  const jobFailedError =
    job.data && (job.data.status === 'FAILED' || job.data.status === 'INTERRUPTED')
      ? {
          code: job.data.error?.code || job.data.status,
          message:
            job.data.error?.message ||
            job.data.message ||
            'The training job did not finish. Please try again.',
        }
      : null;

  const isUntrained = result.error?.code === 'NO_TRAINED_MODELS';
  const busyOrRunning = job.busy || isPolling;

  return (
    <>
      <div className="model-toolbar">
        <div>
          <strong>Compare on validation data</strong>
          <span>
            Models share the same split and seed and are always compared against random-ranking and
            prior-rate baselines.
          </span>
          <fieldset style={{ border: 0, padding: 0, margin: '0.5rem 0 0' }}>
            <legend className="muted">Models to train</legend>
            {MODEL_OPTIONS.map((opt) => (
              <label
                key={opt.id}
                style={{
                  marginRight: '1rem',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.35rem',
                }}
              >
                <input
                  type="checkbox"
                  checked={selectedModels.includes(opt.id)}
                  onChange={() => toggleModel(opt.id)}
                  disabled={busyOrRunning}
                  style={{ width: 'auto', minHeight: 'auto', padding: 0 }}
                />
                {opt.label}
              </label>
            ))}
          </fieldset>
        </div>
        <button
          type="button"
          onClick={train}
          disabled={busyOrRunning || selectedModels.length === 0}
        >
          {job.busy ? 'Starting…' : isPolling ? 'Training…' : 'Train models'}
        </button>
      </div>

      {job.busy ? <LoadingState label="Starting training…" /> : null}
      {isPolling ? (
        <LoadingState
          label={`Training job: ${job.data.status}${job.data.message ? ` — ${job.data.message}` : ''}`}
        />
      ) : null}
      {job.error ? <ErrorState error={job.error} /> : null}
      {jobFailedError ? <ErrorState error={jobFailedError} /> : null}
      {job.data && !isPolling && !jobFailedError ? (
        <p className="model-job-status" role="status">
          Training job: {job.data.status}
          {job.data.message ? ` (${job.data.message})` : ''}
        </p>
      ) : null}

      {isUntrained ? (
        <EmptyState title="No models trained yet">
          <p>
            Save your target and features in <Link to="/setup">Step 2</Link>, then click{' '}
            <strong>Train models</strong> above to compare Logistic Regression, XGBoost, and
            required baselines.
          </p>
        </EmptyState>
      ) : (
        <ApiStates result={result}>
          {(cmp) => {
            const pAtKLabel = cmp.k ? `Precision@${cmp.k}` : 'Precision@K';
            const selectedEntry = cmp.models.find(
              (m) => m.model_name === cmp.selected_model && m.test_metrics,
            );
            const testBaselines = cmp.baselines.filter((b) => b.test_metrics);

            return (
              <>
                <p className="model-selection">
                  Compared on <strong>{cmp.selection_basis}</strong> data using{' '}
                  <strong>{cmp.primary_metric}</strong>
                  {cmp.k ? ` (K=${cmp.k})` : ''}. Selected:{' '}
                  <strong>{cmp.selected_model || 'none'}</strong>.
                </p>

                <DataTable
                  caption="Validation comparison (candidate models and reference baselines)"
                  columns={[
                    { key: 'name', label: 'Model' },
                    { key: 'status', label: 'Status' },
                    { key: 'pr_auc', label: 'PR-AUC', render: (r) => fmt(r.m?.pr_auc) },
                    {
                      key: 'p_at_k',
                      label: pAtKLabel,
                      render: (r) => fmt(r.m?.precision_at_k),
                    },
                    { key: 'roc_auc', label: 'ROC-AUC', render: (r) => fmt(r.m?.roc_auc) },
                    { key: 'f1', label: 'F1', render: (r) => fmt(r.m?.f1) },
                    { key: 'precision', label: 'Precision', render: (r) => fmt(r.m?.precision) },
                    { key: 'recall', label: 'Recall', render: (r) => fmt(r.m?.recall) },
                    { key: 'brier', label: 'Brier', render: (r) => fmt(r.m?.brier) },
                    {
                      key: 'train_s',
                      label: 'Train time',
                      render: (r) => fmtSeconds(r.training_time_s),
                    },
                    {
                      key: 'infer_s',
                      label: 'Infer time',
                      render: (r) => fmtSeconds(r.inference_time_s),
                    },
                    { key: 'score_type', label: 'Score type' },
                    { key: 'note', label: 'Notes & limitations' },
                  ]}
                  rows={[
                    ...cmp.models.map((m) => ({
                      name: m.model_name,
                      status: m.status,
                      m: m.validation_metrics,
                      training_time_s: m.training_time_s,
                      inference_time_s: m.inference_time_s,
                      score_type: scoreTypeLabel(m),
                      note: modelNote(m),
                    })),
                    ...cmp.baselines.map((b) => ({
                      name: `baseline: ${b.name}`,
                      status: 'reference',
                      m: b.validation_metrics,
                      training_time_s: null,
                      inference_time_s: null,
                      score_type: 'Baseline',
                      note: 'A useful model must beat this.',
                    })),
                  ]}
                />

                {selectedEntry ? (
                  <section className="report-panel" aria-label="Final holdout test evaluation">
                    <h2>Holdout test evaluation (touched once)</h2>
                    <p className="muted">
                      Model selection used {cmp.selection_basis} metrics only. The holdout test set
                      was evaluated once for the selected model ({selectedEntry.model_name})
                      alongside the reference baselines.
                    </p>
                    <DataTable
                      columns={[
                        { key: 'name', label: 'Model' },
                        { key: 'pr_auc', label: 'PR-AUC', render: (r) => fmt(r.m?.pr_auc) },
                        {
                          key: 'p_at_k',
                          label: pAtKLabel,
                          render: (r) => fmt(r.m?.precision_at_k),
                        },
                        { key: 'roc_auc', label: 'ROC-AUC', render: (r) => fmt(r.m?.roc_auc) },
                        { key: 'f1', label: 'F1', render: (r) => fmt(r.m?.f1) },
                        { key: 'brier', label: 'Brier', render: (r) => fmt(r.m?.brier) },
                      ]}
                      rows={[
                        { name: selectedEntry.model_name, m: selectedEntry.test_metrics },
                        ...testBaselines.map((b) => ({
                          name: `baseline: ${b.name}`,
                          m: b.test_metrics,
                        })),
                      ]}
                    />
                  </section>
                ) : null}
              </>
            );
          }}
        </ApiStates>
      )}
    </>
  );
}

/** Step 5 (A3, T-019..T-024): train and compare models against baselines. */
export default function ModelsPage({ pollIntervalMs = 500 }) {
  return (
    <div>
      <PageHeading
        step="Step 5"
        title="Compare models"
        description="Evaluate candidate models against your chosen metric and baseline rankings."
      />
      <RequireSession>
        {(id) => <Models sessionId={id} pollIntervalMs={pollIntervalMs} />}
      </RequireSession>
    </div>
  );
}

Models.propTypes = {
  sessionId: PropTypes.string.isRequired,
  pollIntervalMs: PropTypes.number.isRequired,
};

ModelsPage.propTypes = {
  pollIntervalMs: PropTypes.number,
};
