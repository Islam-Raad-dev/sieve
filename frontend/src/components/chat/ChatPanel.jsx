import { useEffect, useRef, useState } from 'react';
import { api, streamChat } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { useSession } from '../../app/SessionContext.jsx';
import { ErrorState, LoadingState } from '../StateViews.jsx';

export const CLOUD_NOTICE =
  "Your questions and summaries of Sieve's results are processed by a cloud LLM (Qwen on Groq). Your uploaded data is never sent, and email addresses and phone numbers in your questions are removed first.";

export const THINKING = 'Thinking…';
export const NO_ANSWER = 'The assistant did not answer. Please try again.';

/**
 * Chat with the assistant. The backend decides what the LLM sees; this component only
 * sends the user's message and renders the streamed answer as plain text (T-032): each
 * `message` event adds its text to one growing answer.
 * The rest of the app works fully without chat.
 */
export function ChatPanel() {
  const { sessionId } = useSession();
  const health = useApi(() => api.health(), []);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);
  const nextId = useRef(0);
  const logRef = useRef(null);

  // Keep the newest message in view while an answer streams in.
  useEffect(() => {
    const log = logRef.current;
    if (log) log.scrollTop = log.scrollHeight;
  }, [messages]);

  const llm = health.data?.llm;
  const canChat = Boolean(llm?.available && sessionId);

  function sendOnEnter(event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      event.currentTarget.form.requestSubmit();
    }
  }

  async function send(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || !sessionId) return;
    setDraft('');
    setError(null);
    setSending(true);
    const answerId = nextId.current + 1;
    nextId.current += 2;
    setMessages((m) => [
      ...m,
      { id: answerId - 1, role: 'user', text },
      { id: answerId, role: 'assistant', text: '', pending: true },
    ]);
    const updateAnswer = (change) =>
      setMessages((m) => m.map((msg) => (msg.id === answerId ? { ...msg, ...change(msg) } : msg)));
    let failed = false;
    try {
      await streamChat(sessionId, text, ({ event: type, data }) => {
        if (type === 'message' && data.text) {
          updateAnswer((msg) => ({ text: msg.text + data.text }));
        } else if (type === 'status' && data.llm_available === false && data.reason) {
          updateAnswer(() => ({ text: data.reason }));
        }
      });
    } catch (err) {
      failed = true;
      setError(err);
    } finally {
      // An empty answer after a failed request is dropped: the error box explains it.
      setMessages((m) =>
        m
          .filter((msg) => !(msg.id === answerId && failed && !msg.text))
          .map((msg) =>
            msg.id === answerId ? { ...msg, pending: false, text: msg.text || NO_ANSWER } : msg,
          ),
      );
      setSending(false);
    }
  }

  return (
    <aside className="chat" aria-label="Chat assistant">
      <h2>Assistant</h2>
      <p className="notice">{CLOUD_NOTICE}</p>
      {health.loading ? <LoadingState label="Checking the assistant…" /> : null}
      {health.error ? <ErrorState error={health.error} onRetry={health.reload} /> : null}
      {llm && !llm.available ? (
        <div className="state state-empty" role="status">
          <strong>LLM unavailable</strong>
          <div>{llm.reason}</div>
        </div>
      ) : null}
      <ol ref={logRef} className="chat-log" aria-live="polite" aria-busy={sending}>
        {messages.map((m) => (
          <li key={m.id} className={`chat-${m.role}${m.pending ? ' chat-pending' : ''}`}>
            {m.text || (m.pending ? THINKING : '')}
          </li>
        ))}
      </ol>
      {error ? <ErrorState error={error} /> : null}
      <form className="chat-composer" onSubmit={send}>
        <label htmlFor="chat-input" className="sr-only">
          Message
        </label>
        <textarea
          id="chat-input"
          rows={2}
          value={draft}
          maxLength={2000}
          disabled={!canChat || sending}
          placeholder={canChat ? 'Ask about your leads…' : 'Chat is unavailable'}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={sendOnEnter}
        />
        <button type="submit" disabled={!canChat || sending || !draft.trim()}>
          Send
        </button>
      </form>
    </aside>
  );
}
