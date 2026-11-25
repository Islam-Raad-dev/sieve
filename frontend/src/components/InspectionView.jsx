import PropTypes from 'prop-types';
import { DataTable } from './DataTable.jsx';

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** Dataset inspection: size, columns with types, and a few sample rows (plain text). */
export function InspectionView({ inspection }) {
  const sampleColumns = inspection.column_info.map((c) => ({ key: c.name, label: c.name }));
  return (
    <section aria-label="Dataset overview">
      <dl className="stats">
        <div>
          <dt>Rows</dt>
          <dd>{inspection.rows.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Columns</dt>
          <dd>{inspection.columns}</dd>
        </div>
        <div>
          <dt>File size</dt>
          <dd>{formatBytes(inspection.file_size_bytes)}</dd>
        </div>
        <div>
          <dt>Memory</dt>
          <dd>{formatBytes(inspection.memory_usage_bytes)}</dd>
        </div>
      </dl>
      <h3>Columns</h3>
      <DataTable
        columns={[
          { key: 'name', label: 'Column' },
          { key: 'dtype', label: 'Type' },
          { key: 'missing_count', label: 'Missing' },
          { key: 'unique_count', label: 'Distinct values' },
        ]}
        rows={inspection.column_info}
      />
      <h3>Sample rows</h3>
      <DataTable columns={sampleColumns} rows={inspection.sample_records} />
    </section>
  );
}

InspectionView.propTypes = {
  inspection: PropTypes.shape({
    rows: PropTypes.number.isRequired,
    columns: PropTypes.number.isRequired,
    column_info: PropTypes.arrayOf(
      PropTypes.shape({
        name: PropTypes.string.isRequired,
        dtype: PropTypes.string.isRequired,
        missing_count: PropTypes.number.isRequired,
        unique_count: PropTypes.number.isRequired,
      }),
    ).isRequired,
    sample_records: PropTypes.arrayOf(PropTypes.object).isRequired,
    memory_usage_bytes: PropTypes.number.isRequired,
    file_size_bytes: PropTypes.number.isRequired,
  }).isRequired,
};
