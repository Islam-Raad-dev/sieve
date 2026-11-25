import PropTypes from 'prop-types';

const ORDER = { BLOCKER: 0, WARNING: 1, INFO: 2 };
const LABEL = {
  BLOCKER: 'Blocker: cannot continue',
  WARNING: 'Warning: needs your confirmation',
  INFO: 'Info',
};

/**
 * Displays BLOCKER / WARNING / INFO findings. Optional acknowledgement checkboxes for
 * WARNINGs (BLOCKERs can never be acknowledged). All text is rendered as plain text.
 */
export function FindingList({ findings, acknowledged = [], onToggleAcknowledge }) {
  if (!findings.length) return <p className="muted">No issues found.</p>;
  const sorted = [...findings].sort((a, b) => ORDER[a.severity] - ORDER[b.severity]);
  return (
    <ul className="findings">
      {sorted.map((f) => (
        <li key={f.id} className={`finding finding-${f.severity.toLowerCase()}`}>
          <span className="badge">{LABEL[f.severity] || f.severity}</span>
          <strong>{f.title}</strong>
          <p>{f.message}</p>
          {f.severity === 'WARNING' && onToggleAcknowledge ? (
            <label>
              <input
                type="checkbox"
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
});

FindingList.propTypes = {
  findings: PropTypes.arrayOf(findingShape).isRequired,
  acknowledged: PropTypes.arrayOf(PropTypes.string),
  onToggleAcknowledge: PropTypes.func,
};
