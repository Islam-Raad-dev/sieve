import PropTypes from 'prop-types';

/** Shown while an API call is running. */
export function LoadingState({ label = 'Loading…' }) {
  return (
    <div className="state state-loading" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      {label}
    </div>
  );
}
LoadingState.propTypes = { label: PropTypes.string };

/** Shown when there is nothing to display yet. */
export function EmptyState({ title, children }) {
  return (
    <div className="state state-empty">
      <strong>{title}</strong>
      {children ? <div>{children}</div> : null}
    </div>
  );
}
EmptyState.propTypes = { title: PropTypes.string.isRequired, children: PropTypes.node };

/** Shown when an API call failed. `error` is an ApiError (code + user-safe message). */
export function ErrorState({ error, onRetry }) {
  const notReady = error?.code === 'NOT_IMPLEMENTED';
  return (
    <div className={`state ${notReady ? 'state-empty' : 'state-error'}`} role="alert">
      <strong>{notReady ? 'Coming soon' : 'Something went wrong'}</strong>
      <div>{error?.message || 'Unknown error.'}</div>
      {error?.code ? <small className="muted">Code: {error.code}</small> : null}
      {onRetry && !notReady ? (
        <button type="button" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}
ErrorState.propTypes = {
  error: PropTypes.shape({ code: PropTypes.string, message: PropTypes.string }),
  onRetry: PropTypes.func,
};

/**
 * Render loading / error / empty / data for a useApi() result.
 * @param {{result: {data:any,error:any,loading:boolean,reload:Function}, children: Function}} props
 */
export function ApiStates({ result, children, emptyTitle = 'Nothing to show yet.' }) {
  if (result.loading) return <LoadingState />;
  if (result.error) return <ErrorState error={result.error} onRetry={result.reload} />;
  if (!result.data) return <EmptyState title={emptyTitle} />;
  return children(result.data);
}
ApiStates.propTypes = {
  result: PropTypes.shape({
    data: PropTypes.any,
    error: PropTypes.object,
    loading: PropTypes.bool.isRequired,
    reload: PropTypes.func,
  }).isRequired,
  children: PropTypes.func.isRequired,
  emptyTitle: PropTypes.string,
};
