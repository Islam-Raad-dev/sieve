import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { SessionProvider } from '../../app/SessionContext.jsx';

import { ChatPanel } from './ChatPanel.jsx';

vi.mock('../../api/client.js', async () => {
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { api: makeMockApi(), streamChat: vi.fn(), USE_MOCKS: false };
});

describe('ChatPanel', () => {
  it('shows the LLM-unavailable state with its reason and the cloud notice', async () => {
    render(
      <SessionProvider initialSessionId="0123456789abcdef0123456789abcdef">
        <ChatPanel />
      </SessionProvider>,
    );
    expect(await screen.findByText('LLM unavailable')).toBeInTheDocument();
    expect(screen.getByText(/no Ollama Cloud API key/)).toBeInTheDocument();
    expect(screen.getByText(/processed by a cloud LLM/)).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeDisabled();
  });
});
