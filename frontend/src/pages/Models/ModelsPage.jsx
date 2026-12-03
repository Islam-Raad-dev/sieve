import PropTypes from 'prop-types';
import { useState } from 'react';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { DataTable } from '../../components/DataTable.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, ErrorState, LoadingState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

const fmt = (v) => (typeof v === 'number' ? v.toFixed(3) : null);

function Models({ sessionId }) {
  const result = useApi(() => api.getModels(sessionId), [sessionId]);
  const [job, setJob] = useState({ busy: false, error: null, data: null });

  async function train() {
    setJob({ busy: true, error: null, data: null });
    try {
      setJob({ busy: false, error: null, data: await api.train(sessionId, {}) });
    } catch (error) {
      setJob({ busy: false, error, data: null });
    }
  }

  return (
    <>
      <div className="model-toolbar">
        <div>
          <strong>Compare on validation data</strong>
          <span>Models are evaluated against the same primary metric and ranking baselines.</span>
        </div>
        <button type="button" onClick={train} disabled={job.busy}>
          {job.busy ? 'Starting…' : 'Train models'}
        </button>
      </div>
      {job.busy ? <LoadingState label="Starting training…" /> : null}
      {job.error ? <ErrorState error={job.error} /> : null}
      {job.data ? (
        <p className="model-job-status" role="status">
          Training job: {job.data.status}
        </p>
      ) : null}
      <ApiStates result={result}>
        {(cmp) => (
          <>
            <p className="model-selection">
              Compared on validation data using <strong>{cmp.primary_metric}</strong>. Selected:{' '}
              <strong>{cmp.selected_model || 'none'}</strong>.
            </p>
            <DataTable
              columns={[
                { key: 'name', label: 'Model' },
                { key: 'status', label: 'Status' },
                { key: 'pr_auc', label: 'PR-AUC', render: (r) => fmt(r.m?.pr_auc) },
                { key: 'p_at_k', label: 'Precision@K', render: (r) => fmt(r.m?.precision_at_k) },
                { key: 'roc_auc', label: 'ROC-AUC', render: (r) => fmt(r.m?.roc_auc) },
                { key: 'note', label: 'Note' },
              ]}
              rows={[
                ...cmp.models.map((m) => ({
                  name: m.model_name,
                  status: m.status,
                  m: m.validation_metrics,
                  note: m.reason || m.limitations.join(' '),
                })),
                ...cmp.baselines.map((b) => ({
                  name: `baseline: ${b.name}`,
                  status: 'reference',
                  m: b.validation_metrics,
                  note: 'A useful model must beat this.',
                })),
              ]}
            />
          </>
        )}
      </ApiStates>
    </>
  );
}

/** Step 5 (A3, T-019..T-024): train and compare models against baselines. */
export default function ModelsPage() {
  return (
    <div>
      <PageHeading
        step="Step 5"
        title="Compare models"
        description="Evaluate candidate models against your chosen metric and baseline rankings."
      />
      <RequireSession>{(id) => <Models sessionId={id} />}</RequireSession>
    </div>
  );
}

Models.propTypes = { sessionId: PropTypes.string.isRequired };
