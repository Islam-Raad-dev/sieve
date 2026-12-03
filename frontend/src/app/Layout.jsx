import { useEffect, useRef } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router';
import { USE_MOCKS } from '../api/client.js';
import { ChatPanel } from '../components/chat/ChatPanel.jsx';
import { WORKFLOW } from './routes.js';

/** App shell: workflow navigation, page content, chat panel. */
export default function Layout() {
  const { pathname } = useLocation();
  const navigationRef = useRef(null);

  useEffect(() => {
    const revealActiveStep = () => {
      if (window.innerWidth > 1160) return;
      const navigation = navigationRef.current;
      const activeLink = navigation?.querySelector('a.active');
      if (!navigation || !activeLink) return;

      const navigationBounds = navigation.getBoundingClientRect();
      const activeBounds = activeLink.getBoundingClientRect();
      if (
        activeBounds.left < navigationBounds.left ||
        activeBounds.right > navigationBounds.right
      ) {
        activeLink.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
      }
    };

    revealActiveStep();
    window.addEventListener('resize', revealActiveStep);
    return () => window.removeEventListener('resize', revealActiveStep);
  }, [pathname]);

  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand" aria-label="Sieve dashboard">
          <img src="/sieve-logo.png" alt="Sieve — Lead-conversion intelligence" />
        </NavLink>
        <div className="topbar-context">
          <span className="topbar-context-mark" aria-hidden="true">
            S
          </span>
          <span>
            <strong>Lead intelligence</strong>
            <small>Conversion workspace</small>
          </span>
        </div>
        <div className="topbar-status">
          {USE_MOCKS ? <span className="badge mock">Mock data</span> : null}
        </div>
      </header>
      <nav ref={navigationRef} aria-label="Workflow" className="sidenav">
        <div className="sidenav-heading">
          <span>WORKSPACE</span>
          <strong>Your workflow</strong>
        </div>
        <NavLink to="/" end className="nav-home">
          <span className="nav-home-mark" aria-hidden="true">
            ◈
          </span>
          <span>Dashboard</span>
        </NavLink>
        <div className="nav-steps">
          {WORKFLOW.map((step) => {
            const [, number, label] = step.label.match(/^(\d+)\.\s*(.*)$/) || [];
            return (
              <NavLink key={step.path} to={step.path} aria-label={step.label} title={step.label}>
                <span className="nav-step-number" aria-hidden="true">
                  {number}
                </span>
                <span className="nav-step-label">{label || step.label}</span>
              </NavLink>
            );
          })}
        </div>
      </nav>
      <main className="content">
        <Outlet />
      </main>
      <ChatPanel />
    </div>
  );
}
