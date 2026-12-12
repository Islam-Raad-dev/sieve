import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, streamChat } from '../../api/client.js';
import { SessionProvider } from '../../app/SessionContext.jsx';

import { ChatPanel } from './ChatPanel.jsx';

vi.mock('../../api/client.js', async () => {
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { api: makeMockApi(), streamChat: vi.fn(), USE_MOCKS: false };
});

describe('ChatPanel', () => {
  beforeEach(() => vi.clearAllMocks());

  it('shows the LLM-unavailable state with its reason and the cloud notice', async () => {
    render(
      <SessionProvider initialSessionId="0123456789abcdef0123456789abcdef">
        <ChatPanel />
      </SessionProvider>,
    );
    expect(await screen.findByText('LLM unavailable')).toBeInTheDocument();
    expect(screen.getByText(/no cloud LLM API key/)).toBeInTheDocument();
    expect(screen.getByText(/processed by a cloud LLM/)).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeDisabled();
  });

  it('streams progressive delta events and renders text safely without duplicating on final message', async () => {
    api.health.mockResolvedValueOnce({
      status: 'ok',
      version: '0.1.0',
      llm: { available: true, reason: null },
      tabpfn: { available: true, reason: null },
    });
    streamChat.mockImplementationOnce(async (_sid, _msg, onEvent) => {
      onEvent({ event: 'status', data: { llm_available: true } });
      onEvent({ event: 'delta', data: { text: 'Your dataset has ' } });
      onEvent({ event: 'delta', data: { text: '300 leads & <b>plain</b>.' } });
      onEvent({
        event: 'message',
        data: { text: 'Your dataset has 300 leads & <b>plain</b>.' },
      });
      onEvent({ event: 'done', data: {} });
    });

    render(
      <SessionProvider initialSessionId="0123456789abcdef0123456789abcdef">
        <ChatPanel />
      </SessionProvider>,
    );

    const input = await screen.findByRole('textbox');
    await userEvent.type(input, 'How many leads?');
    await userEvent.click(screen.getByRole('button', { name: 'Send' }));

    const matches = await screen.findAllByText('Your dataset has 300 leads & <b>plain</b>.');
    expect(matches).toHaveLength(1);
    expect(document.querySelector('b')).toBeNull();
  });
});
