import { NavLink, Outlet } from 'react-router';
import { USE_MOCKS } from '../api/client.js';
import { ChatPanel } from '../components/chat/ChatPanel.jsx';
import { WORKFLOW } from './routes.js';

/** App shell: workflow navigation, page content, chat panel. */
export default function Layout() {
  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand" aria-label="Sieve dashboard">
          <img src="/sieve-logo.png" alt="Sieve — Lead-conversion intelligence" />
        </NavLink>
        {USE_MOCKS ? <span className="badge mock">Mock data</span> : null}
      </header>
      <nav aria-label="Workflow" className="sidenav">
        <NavLink to="/" end>
          Dashboard
        </NavLink>
        {WORKFLOW.map((step) => (
          <NavLink key={step.path} to={step.path}>
            {step.label}
          </NavLink>
        ))}
      </nav>
      <main className="content">
        <Outlet />
      </main>
      <ChatPanel />
    </div>
  );
}
