import { Link } from 'react-router';
import { api } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { useSession } from '../../app/SessionContext.jsx';
import { ApiStates } from '../../components/StateViews.jsx';
import { WORKFLOW } from '../../app/routes.js';

/** Dashboard (A6, T-033). For now: backend status and the workflow steps. */
export default function DashboardPage() {
  const { sessionId } = useSession();
  const health = useApi(() => api.health(), []);
  return (
    <div>
      <h1>Sieve dashboard</h1>
      <ApiStates result={health}>
        {(h) => (
          <ul className="status-list">
            <li>
              Backend: {h.status} (v{h.version})
            </li>
            <li>
              Chat assistant: {h.llm.available ? 'available' : `unavailable: ${h.llm.reason}`}
            </li>
            <li>TabPFN: {h.tabpfn.available ? 'available' : `unavailable: ${h.tabpfn.reason}`}</li>
          </ul>
        )}
      </ApiStates>
      <p>{sessionId ? 'A dataset is loaded.' : 'No dataset loaded yet.'}</p>
      <ol>
        {WORKFLOW.map((step) => (
          <li key={step.path}>
            <Link to={step.path}>{step.label}</Link>
          </li>
        ))}
      </ol>
    </div>
  );
}
