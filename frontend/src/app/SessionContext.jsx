import { createContext, useCallback, useContext, useMemo, useState } from 'react';
import PropTypes from 'prop-types';

const KEY = 'sieve.sessionId';
const SessionContext = createContext(null);

function readStored() {
  try {
    return window.sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function writeStored(id) {
  try {
    if (id) window.sessionStorage.setItem(KEY, id);
    else window.sessionStorage.removeItem(KEY);
  } catch {
    // storage may be unavailable; the session ID then lives in memory only
  }
}

/** Holds the current session ID (only the ID; the data stays on the backend). */
export function SessionProvider({ children, initialSessionId }) {
  const [sessionId, setId] = useState(() => initialSessionId ?? readStored());
  const setSessionId = useCallback((id) => {
    writeStored(id);
    setId(id);
  }, []);
  const value = useMemo(() => ({ sessionId, setSessionId }), [sessionId, setSessionId]);
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

SessionProvider.propTypes = {
  children: PropTypes.node.isRequired,
  initialSessionId: PropTypes.string,
};

export function useSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error('useSession must be used inside SessionProvider');
  return ctx;
}
