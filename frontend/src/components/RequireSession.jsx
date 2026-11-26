import PropTypes from 'prop-types';
import { Link } from 'react-router';
import { useSession } from '../app/SessionContext.jsx';
import { EmptyState } from './StateViews.jsx';

/** Shows an empty state until a dataset is uploaded; otherwise renders children(sessionId). */
export function RequireSession({ children }) {
  const { sessionId } = useSession();
  if (!sessionId) {
    return (
      <EmptyState title="No dataset yet">
        <Link to="/upload">Upload a CSV of historical leads</Link> to start.
      </EmptyState>
    );
  }
  return children(sessionId);
}

RequireSession.propTypes = { children: PropTypes.func.isRequired };
