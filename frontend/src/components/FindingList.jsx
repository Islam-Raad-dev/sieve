import PropTypes from 'prop-types';

const ORDER = { BLOCKER: 0, WARNING: 1, INFO: 2 };
const LABEL = {
  BLOCKER: 'Blocker: cannot continue',
  WARNING: 'Warning: needs your confirmation',
  INFO: 'Info',
};
const RISK_ORDER = { high: 0, medium: 1, low: 2 };
const RISK_LABEL = {
  high: 'High risk',
  medium: 'Medium risk',
  low: 'Low risk: please check it',
};

/**
 * Short plain-language summary of a finding's numeric details. Leakage thresholds are scores
 * from 0.5 to 1, not shares of rows. Exported for tests.
 */
export function detailsText(details = {}, code = '') {
  const parts = [];
  if (typeof details.count === 'number') {
    parts.push(
      typeof details.pct === 'number'
        ? `${details.count} (${details.pct}% of rows)`
        : `${details.count}`,
    );
  }
  if (typeof details.n_unique === 'number') parts.push(`${details.n_unique} distinct values`);
  if (typeof details.threshold === 'number') {
    // Fractions (e.g. 0.3) are shares of rows; whole numbers are counts.
    const t = details.threshold;
    if (code.startsWith('LEAKAGE_')) parts.push(`score limit ${t}`);
    else parts.push(t < 1 ? `limit ${Math.round(t * 1000) / 10}%` : `limit ${t}`);
  }
  return parts.join(' · ');
}

/**
 * Displays BLOCKER / WARNING / INFO findings. Optional acknowledgement checkboxes for
 * WARNINGs (BLOCKERs can never be acknowledged). All text is rendered as plain text.
 */
export function FindingList({ findings, acknowledged = [], onToggleAcknowledge, busy = false }) {
  if (!findings.length) return <p className="muted">No issues found.</p>;
  const rank = (f) => ORDER[f.severity] * 10 + (f.risk ? RISK_ORDER[f.risk] : 0);
  const sorted = [...findings].sort((a, b) => rank(a) - rank(b));
  return (
    <ul className="findings">
      {sorted.map((f) => (
        <li key={f.id} className={`finding finding-${f.severity.toLowerCase()}`}>
          <span className="badge">{LABEL[f.severity] || f.severity}</span>
          <strong>{f.title}</strong>
          {f.risk ? <p className={`finding-risk risk-${f.risk}`}>{RISK_LABEL[f.risk]}</p> : null}
          {f.column ? (
            <p className="finding-column">
              Column: <code>{f.column}</code>
            </p>
          ) : null}
          <p>{f.message}</p>
          {detailsText(f.details, f.code) ? (
            <p className="muted">{detailsText(f.details, f.code)}</p>
          ) : null}
          {f.severity === 'WARNING' && onToggleAcknowledge ? (
            <label className="finding-acknowledge">
              <input
                type="checkbox"
                disabled={busy}
                checked={acknowledged.includes(f.id)}
                onChange={() => onToggleAcknowledge(f.id)}
              />{' '}
              I understand and want to continue
            </label>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

export const findingShape = PropTypes.shape({
  id: PropTypes.string.isRequired,
  severity: PropTypes.oneOf(['BLOCKER', 'WARNING', 'INFO']).isRequired,
  code: PropTypes.string.isRequired,
  title: PropTypes.string.isRequired,
  message: PropTypes.string.isRequired,
  column: PropTypes.string,
  details: PropTypes.objectOf(PropTypes.number),
  risk: PropTypes.oneOf(['high', 'medium', 'low']),
});

FindingList.propTypes = {
  findings: PropTypes.arrayOf(findingShape).isRequired,
  acknowledged: PropTypes.arrayOf(PropTypes.string),
  onToggleAcknowledge: PropTypes.func,
  busy: PropTypes.bool,
};
