import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, streamChat } from '../../api/client.js';
import { ApiError } from '../../api/errors.js';
import { SessionProvider } from '../../app/SessionContext.jsx';

import { ChatPanel, NO_ANSWER, THINKING } from './ChatPanel.jsx';

vi.mock('../../api/client.js', async () => {
  const { makeMockApi } = await import('../../test/mockApi.js');
  return { api: makeMockApi(), streamChat: vi.fn(), USE_MOCKS: false };
});

const SESSION = '0123456789abcdef0123456789abcdef';
const AVAILABLE = { status: 'ok', llm: { available: true, reason: null } };

function renderPanel() {
  return render(
    <SessionProvider initialSessionId={SESSION}>
      <ChatPanel />
    </SessionProvider>,
  );
}

async function ask(question) {
  const box = await screen.findByRole('textbox');
  await waitFor(() => expect(box).toBeEnabled());
  await userEvent.type(box, question);
  await userEvent.click(screen.getByRole('button', { name: 'Send' }));
}

afterEach(() => {
  vi.clearAllMocks();
});

describe('ChatPanel', () => {
  it('shows the LLM-unavailable state with its reason and the cloud notice', async () => {
    renderPanel();
    expect(await screen.findByText('LLM unavailable')).toBeInTheDocument();
    expect(screen.getByText(/no cloud LLM API key/)).toBeInTheDocument();
    expect(screen.getByText(/processed by a cloud LLM/)).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeDisabled();
  });

  it('grows one answer from streamed pieces and shows Thinking until the first piece', async () => {
    api.health.mockResolvedValueOnce(AVAILABLE);
    let send;
    let finish;
    streamChat.mockImplementation(
      (sessionId, message, onEvent) =>
        new Promise((resolve) => {
          send = onEvent;
          finish = resolve;
        }),
    );
    renderPanel();
    await ask('How many leads?');

    expect(streamChat).toHaveBeenCalledWith(SESSION, 'How many leads?', expect.any(Function));
    expect(screen.getByText('How many leads?')).toBeInTheDocument();
    expect(screen.getByText(THINKING)).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeDisabled();

    send({ event: 'status', data: { llm_available: true, reason: null } });
    send({ event: 'message', data: { text: 'Your file has ' } });
    expect(await screen.findByText('Your file has')).toBeInTheDocument();
    expect(screen.queryByText(THINKING)).not.toBeInTheDocument();

    send({ event: 'message', data: { text: '300 leads.' } });
    send({ event: 'done', data: {} });
    finish();

    expect(await screen.findByText('Your file has 300 leads.')).toBeInTheDocument();
    const log = screen.getByRole('list');
    expect(log.querySelectorAll('.chat-assistant')).toHaveLength(1);
    await waitFor(() => expect(screen.getByRole('textbox')).toBeEnabled());
  });

  it('sends with Enter and adds a new line with Shift+Enter', async () => {
    api.health.mockResolvedValueOnce(AVAILABLE);
    streamChat.mockResolvedValue(undefined);
    renderPanel();
    const box = await screen.findByRole('textbox');
    await waitFor(() => expect(box).toBeEnabled());
    await userEvent.type(box, 'First line{Shift>}{Enter}{/Shift}second line');
    expect(streamChat).not.toHaveBeenCalled();
    await userEvent.type(box, '{Enter}');
    expect(streamChat).toHaveBeenCalledWith(
      SESSION,
      'First line\nsecond line',
      expect.any(Function),
    );
  });

  it('shows the reason when the backend reports the LLM as unavailable', async () => {
    api.health.mockResolvedValueOnce(AVAILABLE);
    streamChat.mockImplementation(async (sessionId, message, onEvent) => {
      onEvent({ event: 'status', data: { llm_available: false, reason: 'No API key.' } });
      onEvent({ event: 'done', data: {} });
    });
    renderPanel();
    await ask('Hello');
    expect(await screen.findByText('No API key.')).toBeInTheDocument();
  });

  it('says so when the stream ends without an answer', async () => {
    api.health.mockResolvedValueOnce(AVAILABLE);
    streamChat.mockImplementation(async (sessionId, message, onEvent) => {
      onEvent({ event: 'done', data: {} });
    });
    renderPanel();
    await ask('Hello');
    expect(await screen.findByText(NO_ANSWER)).toBeInTheDocument();
  });

  it('shows the error and no empty answer when the request fails', async () => {
    api.health.mockResolvedValueOnce(AVAILABLE);
    streamChat.mockRejectedValueOnce(new ApiError('NETWORK_ERROR', 'Cannot reach the backend.', 0));
    renderPanel();
    await ask('Hello');
    expect(await screen.findByText(/Cannot reach the backend/)).toBeInTheDocument();
    expect(screen.queryByText(THINKING)).not.toBeInTheDocument();
    expect(screen.queryByText(NO_ANSWER)).not.toBeInTheDocument();
  });
});
