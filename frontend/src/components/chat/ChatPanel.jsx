import { useState } from 'react';
import { api, streamChat } from '../../api/client.js';
import { useApi } from '../../hooks/useApi.js';
import { useSession } from '../../app/SessionContext.jsx';
import { ErrorState, LoadingState } from '../StateViews.jsx';

export const CLOUD_NOTICE =
  "Your questions and summaries of Sieve's results are processed by a cloud LLM (Qwen on Groq). Your uploaded data is never sent, and email addresses and phone numbers in your questions are removed first.";

/**
 * Chat with the assistant. The backend decides what the LLM sees; this component only
 * sends the user's message and renders streamed text as plain text.
 * The rest of the app works fully without chat.
 */
export function ChatPanel() {
  const { sessionId } = useSession();
  const health = useApi(() => api.health(), []);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);

  const llm = health.data?.llm;
  const canChat = Boolean(llm?.available && sessionId);

  async function send(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || !sessionId) return;
    setDraft('');
    setError(null);
    setSending(true);
    let hasStreamedDelta = false;
    setMessages((m) => [...m, { role: 'user', text }]);
    try {
      await streamChat(sessionId, text, ({ event: type, data }) => {
        if (type === 'delta' && data.text) {
          setMessages((prev) => {
            if (!hasStreamedDelta) {
              hasStreamedDelta = true;
              return [...prev, { role: 'assistant', text: data.text, streaming: true }];
            }
            const next = [...prev];
            const last = next[next.length - 1];
            next[next.length - 1] = { ...last, text: `${last.text}${data.text}` };
            return next;
          });
        } else if (type === 'message' && data.text) {
          setMessages((prev) => {
            if (hasStreamedDelta && prev.length > 0 && prev[prev.length - 1].role === 'assistant') {
              const next = [...prev];
              next[next.length - 1] = { role: 'assistant', text: data.text, streaming: false };
              return next;
            }
            return [...prev, { role: 'assistant', text: data.text, streaming: false }];
          });
        } else if (type === 'done') {
          setMessages((prev) =>
            prev.map((item) => (item.streaming ? { ...item, streaming: false } : item)),
          );
        }
      });
    } catch (err) {
      setError(err);
    } finally {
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
      <ol className="chat-log">
        {messages.map((m, i) => (
          <li key={i} className={`chat-${m.role}`}>
            {m.text}
          </li>
        ))}
      </ol>
      {sending ? (
        <p className="muted" role="status">
          Assistant is responding…
        </p>
      ) : null}
      {error ? <ErrorState error={error} /> : null}
      <form onSubmit={send}>
        <label htmlFor="chat-input" className="sr-only">
          Message
        </label>
        <textarea
          id="chat-input"
          value={draft}
          maxLength={2000}
          disabled={!canChat || sending}
          placeholder={canChat ? 'Ask about your leads…' : 'Chat is unavailable'}
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" disabled={!canChat || sending || !draft.trim()}>
          Send
        </button>
      </form>
    </aside>
  );
}
