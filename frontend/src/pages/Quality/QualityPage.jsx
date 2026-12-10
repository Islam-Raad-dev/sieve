import PropTypes from 'prop-types';
import { useState } from 'react';
import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { FindingList } from '../../components/FindingList.jsx';
import { RequireSession } from '../../components/RequireSession.jsx';
import { ApiStates, ErrorState } from '../../components/StateViews.jsx';
import { PageHeading } from '../../components/PageHeading.jsx';

/**
 * Hide personal-data notes about columns the saved setup leaves out of the model. The backend
 * still reports them because the Setup page needs them. Exported for tests.
 */
export function shownFindings(findings, config) {
  const used = config?.confirmed_features ?? [];
  if (!used.length) return findings;
  return findings.filter((f) => f.code !== 'LIKELY_PII' || used.includes(f.column));
}

/** Findings per severity, e.g. "1 warning, 2 info notes" (same count as the dashboard). */
export function countText(findings) {
  const count = (severity) => findings.filter((f) => f.severity === severity).length;
  const parts = [
    [count('BLOCKER'), 'blocker'],
    [count('WARNING'), 'warning'],
    [count('INFO'), 'info note'],
  ]
    .filter(([n]) => n)
    .map(([n, label]) => `${n} ${label}${n === 1 ? '' : 's'}`);
  return parts.join(', ') || 'No findings';
}

/** PUT /config body: the saved setup with other accepted warnings. Exported for tests. */
export function withAcknowledged(config, acknowledged) {
  const body = { ...config, acknowledged_warnings: acknowledged };
  // Set by the server; the request does not accept them.
  delete body.session_id;
  delete body.updated_at;
  return body;
}

/** Heading and text of the summary box. */
function summaryText({ canContinue, warnings, accepted, hasSetup }) {
  if (!canContinue) {
    return [
      'Action required',
      'This dataset cannot be used until the blockers below are fixed. Blockers cannot be accepted.',
    ];
  }
  if (!warnings) return ['Ready to continue', 'There are no warnings to review.'];
  if (!hasSetup) {
    return ['Review before continuing', 'Save your setup in Step 2 before accepting the warnings.'];
  }
  if (accepted === warnings) {
    return ['Ready to continue', 'You accepted every warning.'];
  }
  return [
    'Review before continuing',
    `${accepted} of ${warnings} warnings accepted. Accept every warning, or change your setup, before training.`,
  ];
}

/** Which setup the checks used. Dataset and user text is shown as plain text. */
function SetupNote({ session }) {
  if (!session) return null;
  if (!session.config) {
    return (
      <>
        Outcome and leakage checks have not run yet: they need the outcome column and prediction
        moment from <Link to="/setup">Step 2</Link>.
      </>
    );
  }
  return (
    <>
      Using your saved setup: outcome column <code>{session.config.target_column}</code>, prediction
      used &quot;{session.config.prediction_moment}&quot;. <Link to="/setup">Change setup</Link>
      {session.config.confirmed_features.length ? (
        <>. Columns you left out of the model are not checked, except for repeated IDs.</>
      ) : null}
    </>
  );
}

SetupNote.propTypes = { session: PropTypes.shape({ config: PropTypes.object }) };

function QualityReport({ sessionId }) {
  const session = useApi(() => api.getSession(sessionId), [sessionId]);
  const [checkedAgain, setCheckedAgain] = useState(false);
  const [checkedAt, setCheckedAt] = useState(null);
  const result = useApi(async () => {
    const report = await api.getQuality(sessionId);
    setCheckedAt(new Date());
    return report;
  }, [sessionId]);
  function recheck() {
    setCheckedAgain(true);
    setSave({ busy: false, error: null, acknowledged: null });
    session.reload();
    result.reload();
  }
  // `acknowledged` is null until the user changes a tick; the saved setup is used until then.
  const [save, setSave] = useState({ busy: false, error: null, acknowledged: null });
  const config = session.data?.config ?? null;

  async function saveAcknowledged(next) {
    const before = save.acknowledged;
    setSave({ busy: true, error: null, acknowledged: next });
    try {
      await api.putConfig(sessionId, withAcknowledged(config, next));
      setSave({ busy: false, error: null, acknowledged: next });
    } catch (error) {
      setSave({ busy: false, error, acknowledged: before });
    }
  }

  return (
    <ApiStates result={{ ...result, loading: result.loading || session.loading }}>
      {(report) => {
        const findings = shownFindings(report.findings, config);
        const warnings = findings.filter((f) => f.severity === 'WARNING').map((f) => f.id);
        const saved = save.acknowledged ?? config?.acknowledged_warnings ?? [];
        const ack = warnings.filter((id) => saved.includes(id));
        const toggle = (id) =>
          saveAcknowledged(ack.includes(id) ? ack.filter((x) => x !== id) : [...ack, id]);
        const [heading, text] = summaryText({
          canContinue: report.can_continue,
          warnings: warnings.length,
          accepted: ack.length,
          hasSetup: Boolean(config),
        });
        return (
          <>
            <div className={`quality-summary ${report.can_continue ? 'is-ready' : 'is-blocked'}`}>
              <span className="quality-summary-icon" aria-hidden="true">
                {report.can_continue ? '✓' : '!'}
              </span>
              <div>
                <strong>{heading}</strong>
                <p>{text}</p>
              </div>
              <span className="quality-count">{countText(findings)}</span>
            </div>
            <p className="muted">
              <SetupNote session={session.data} />{' '}
              <button type="button" onClick={recheck}>
                Re-check
              </button>{' '}
              {checkedAgain && checkedAt ? (
                <span role="status">Checked again at {checkedAt.toLocaleTimeString()}.</span>
              ) : null}
            </p>
            {save.error ? <ErrorState error={save.error} /> : null}
            <FindingList
              findings={findings}
              acknowledged={ack}
              onToggleAcknowledge={config ? toggle : undefined}
              busy={save.busy}
            />
          </>
        );
      }}
    </ApiStates>
  );
}

/** Step 3 (A1, T-012/T-013/T-014): data quality, leakage, and PII findings. */
export default function QualityPage() {
  return (
    <div>
      <PageHeading
        step="Step 3"
        title="Data quality check"
        description="Check for data issues, leakage, and sensitive information before training."
      />
      <RequireSession>{(id) => <QualityReport sessionId={id} />}</RequireSession>
    </div>
  );
}

QualityReport.propTypes = { sessionId: PropTypes.string.isRequired };
