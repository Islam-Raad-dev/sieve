import PropTypes from 'prop-types';
import { useEffect, useState } from 'react';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';
import { PlotlyChart } from '../../components/PlotlyChart.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, EmptyState, ErrorState, LoadingState } from '../../components/StateViews.jsx';

const MODEL_OPTIONS = [
  { id: 'logistic_regression', label: 'Logistic Regression' },
  { id: 'random_forest', label: 'Random Forest' },
  { id: 'xgboost', label: 'XGBoost' },
  { id: 'tabpfn', label: 'TabPFN' },
];

const DEFAULT_CORE_MODELS = ['logistic_regression', 'random_forest', 'xgboost', 'tabpfn'];
const TABPFN_LICENSE_URL = 'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt';

const ACTIVE_JOB_STATUSES = new Set(['QUEUED', 'RUNNING']);

const fmt = (v) => (typeof v === 'number' ? v.toFixed(3) : null);
const fmtWithCi = (v, ci) => {
  const base = fmt(v);
  if (base === null) return null;
  if (ci && typeof ci.lower === 'number' && typeof ci.upper === 'number') {
    return `${base} (${ci.lower.toFixed(3)}–${ci.upper.toFixed(3)})`;
  }
  return base;
};
const fmtSeconds = (v) => (typeof v === 'number' ? `${v.toFixed(2)}s` : null);

function formatSelectionBasis(basis) {
  if (basis === 'validation_selection') return 'validation selection';
  return basis || 'validation';
}

function scoreTypeLabel(model) {
  if (model.status !== 'ok') return null;
  const method = model.calibration?.selected_method;
  if (model.calibrated) {
    return method ? `Calibrated probability (${method})` : 'Calibrated probability';
  }
  return method ? `Relative ranking (${method})` : 'Relative ranking';
}

function modelNote(model) {
  if (model.reason) return model.reason;
  if (Array.isArray(model.limitations) && model.limitations.length > 0) {
    return model.limitations.join(' ');
  }
  return null;
}

function CalibrationPanel({ models, selectedModel }) {
  const calibratedModels = models.filter((m) => m.status === 'ok' && m.calibration);
  const defaultName =
    calibratedModels.find((m) => m.model_name === selectedModel)?.model_name ??
    calibratedModels[0]?.model_name ??
    null;
  const [activeModelName, setActiveModelName] = useState(defaultName);

  useEffect(() => {
    setActiveModelName((prev) =>
      calibratedModels.some((m) => m.model_name === prev) ? prev : defaultName,
    );
  }, [calibratedModels, defaultName]);

  if (calibratedModels.length === 0) return null;

  const activeModel =
    calibratedModels.find((m) => m.model_name === activeModelName) || calibratedModels[0];
  const cal = activeModel.calibration;

  return (
    <section className="report-panel" aria-label="Calibration report">
      <h2>Calibration and score reliability</h2>
      <div className="muted" style={{ marginBottom: '1rem' }}>
        <p style={{ margin: '0 0 0.4rem' }}>
          <strong>Calibration vs. confidence:</strong> Calibration measures whether predicted scores
          match real conversion rates (for example, leads scored 0.30 should convert roughly 30% of
          the time). Confidence describes how sure or extreme a model&apos;s score appears (such as
          0.90), which can still be overconfident if actual conversions are much lower.
        </p>
        <p style={{ margin: 0 }}>
          Calibrators are fitted only on the held-out calibration split and chosen by the lowest
          Brier score on the separate selection split. If no calibrator beats the raw model, scores
          stay labeled as relative rankings instead of real probabilities.
        </p>
      </div>

      {calibratedModels.length > 1 ? (
        <div
          role="group"
          aria-label="Select model calibration report"
          style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}
        >
          {calibratedModels.map((m) => {
            const isActive = m.model_name === activeModel.model_name;
            return (
              <button
                key={m.model_name}
                type="button"
                aria-pressed={isActive}
                onClick={() => setActiveModelName(m.model_name)}
                style={{ opacity: isActive ? 1 : 0.72 }}
              >
                {m.model_name}
              </button>
            );
          })}
        </div>
      ) : null}

      <p className="muted" style={{ marginTop: 0 }}>
        Model: <strong>{activeModel.model_name}</strong> · Selected method:{' '}
        <strong>{cal.selected_method}</strong> · Score interpretation:{' '}
        <strong>
          {cal.score_type === 'calibrated' ? 'Calibrated probability' : 'Relative ranking'}
        </strong>{' '}
        · Selection Brier: <strong>{fmt(cal.brier) ?? '—'}</strong> · Selection log loss:{' '}
        <strong>{fmt(cal.log_loss) ?? '—'}</strong> · Splits: {cal.calibration_set_size} calibration
        / {cal.selection_set_size} selection rows.
      </p>

      {cal.plot ? (
        <div style={{ marginBottom: '1rem' }}>
          <PlotlyChart
            figure={cal.plot}
            title={`${activeModel.model_name}: Calibration curve (selection split)`}
          />
        </div>
      ) : null}

      {Array.isArray(cal.candidates) && cal.candidates.length > 0 ? (
        <DataTable
          caption="Calibration candidates evaluated on the selection split"
          columns={[
            { key: 'method', label: 'Method' },
            { key: 'status', label: 'Status' },
            { key: 'brier', label: 'Brier', render: (r) => fmt(r.brier) },
            { key: 'log_loss', label: 'Log loss', render: (r) => fmt(r.log_loss) },
            { key: 'selected', label: 'Selected', render: (r) => (r.selected ? 'Yes' : 'No') },
            { key: 'reason', label: 'Notes' },
          ]}
          rows={cal.candidates}
        />
      ) : null}

      {Array.isArray(cal.warnings) && cal.warnings.length > 0 ? (
        <ul style={{ marginTop: '0.75rem', paddingLeft: '1.25rem' }}>
          {cal.warnings.map((warning, idx) => (
            <li key={`${activeModel.model_name}-cal-warn-${idx}`}>{warning}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

CalibrationPanel.propTypes = {
  models: PropTypes.arrayOf(PropTypes.object).isRequired,
  selectedModel: PropTypes.string,
};

function Models({ sessionId, pollIntervalMs }) {
  const result = useApi(() => api.getModels(sessionId), [sessionId]);
  const { reload } = result;
  const [selectedModels, setSelectedModels] = useState(DEFAULT_CORE_MODELS);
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
            <strong>Train models</strong> above to compare Logistic Regression, Random Forest,
            XGBoost, TabPFN, and required baselines.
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
                  Compared on <strong>{formatSelectionBasis(cmp.selection_basis)}</strong> data
                  using <strong>{cmp.primary_metric}</strong>
                  {cmp.k ? ` (K=${cmp.k})` : ''}. Selected:{' '}
                  <strong>{cmp.selected_model || 'none'}</strong>.
                </p>

                <DataTable
                  caption="Selection-split comparison (candidate models and reference baselines)"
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
                    { key: 'log_loss', label: 'Log loss', render: (r) => fmt(r.m?.log_loss) },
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

                <CalibrationPanel models={cmp.models} selectedModel={cmp.selected_model} />

                {selectedEntry ? (
                  <section className="report-panel" aria-label="Final holdout test evaluation">
                    <h2>Holdout test evaluation (touched once)</h2>
                    <p className="muted">
                      Model selection used {formatSelectionBasis(cmp.selection_basis)} metrics only.
                      The holdout test set was evaluated once for the selected model (
                      {selectedEntry.model_name}) alongside the reference baselines.
                    </p>
                    <DataTable
                      columns={[
                        { key: 'name', label: 'Model' },
                        {
                          key: 'pr_auc',
                          label: 'PR-AUC',
                          render: (r) => fmtWithCi(r.m?.pr_auc, r.ci?.pr_auc),
                        },
                        {
                          key: 'p_at_k',
                          label: pAtKLabel,
                          render: (r) => fmtWithCi(r.m?.precision_at_k, r.ci?.precision_at_k),
                        },
                        {
                          key: 'roc_auc',
                          label: 'ROC-AUC',
                          render: (r) => fmtWithCi(r.m?.roc_auc, r.ci?.roc_auc),
                        },
                        {
                          key: 'f1',
                          label: 'F1',
                          render: (r) => fmtWithCi(r.m?.f1, r.ci?.f1),
                        },
                        {
                          key: 'brier',
                          label: 'Brier',
                          render: (r) => fmtWithCi(r.m?.brier, r.ci?.brier),
                        },
                        {
                          key: 'log_loss',
                          label: 'Log loss',
                          render: (r) => fmtWithCi(r.m?.log_loss, r.ci?.log_loss),
                        },
                      ]}
                      rows={[
                        {
                          name: selectedEntry.model_name,
                          m: selectedEntry.test_metrics,
                          ci: selectedEntry.test_confidence_intervals,
                        },
                        ...testBaselines.map((b) => ({
                          name: `baseline: ${b.name}`,
                          m: b.test_metrics,
                          ci: null,
                        })),
                      ]}
                    />
                    {selectedEntry.test_confidence_intervals ? (
                      <p className="muted" style={{ marginTop: '0.5rem', fontSize: '0.85rem' }}>
                        Ranges in parentheses are 95% bootstrap confidence intervals (500 resamples
                        of the single holdout test evaluation).
                      </p>
                    ) : null}
                  </section>
                ) : null}
              </>
            );
          }}
        </ApiStates>
      )}

      <p className="muted" style={{ marginTop: '1rem', fontSize: '0.85rem' }}>
        Built with PriorLabs-TabPFN (v2 weights under{' '}
        <a href={TABPFN_LICENSE_URL} target="_blank" rel="noreferrer">
          Prior Labs License v1.1
        </a>
        , Apache 2.0 with attribution).
      </p>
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
