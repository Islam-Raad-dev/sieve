import { useEffect } from 'react';
import PropTypes from 'prop-types';
import { Link } from 'react-router';
import { api } from '../api/client.js';
import { useSession } from '../app/SessionContext.jsx';
import { useApi } from '../hooks/useApi.js';
import { EmptyState, ErrorState, LoadingState } from './StateViews.jsx';

/** Shows an empty state until a dataset is uploaded; otherwise renders children(sessionId). */
export function RequireSession({ children }) {
  const { sessionId, setSessionId } = useSession();
  const validation = useApi(sessionId ? () => api.getSession(sessionId) : null, [sessionId]);

  useEffect(() => {
    if (
      validation.error?.code === 'SESSION_EXPIRED' ||
      validation.error?.code === 'SESSION_NOT_FOUND'
    ) {
      setSessionId(null);
    }
  }, [validation.error, setSessionId]);

  if (!sessionId) {
    return (
      <EmptyState title="No dataset yet">
        <Link to="/upload">Upload a CSV of historical leads</Link> to start.
      </EmptyState>
    );
  }
  if (validation.loading) return <LoadingState label="Checking saved session" />;
  if (validation.error) return <ErrorState error={validation.error} onRetry={validation.reload} />;
  if (!validation.data) return null;
  return children(sessionId);
}

RequireSession.propTypes = { children: PropTypes.func.isRequired };
