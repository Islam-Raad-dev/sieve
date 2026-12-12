/**
 * The ONLY module that talks to the backend. Pages call these functions, never fetch().
 * - Base URL from VITE_API_BASE_URL (default http://localhost:8000).
 * - Mock mode (VITE_USE_MOCKS=true) returns fixtures from ./mocks, no backend needed.
 * - Every failure becomes an ApiError with a user-safe message (backend format:
 *   { error: { code, message } }).
 * The frontend never calls the LLM provider directly and never computes metrics.
 */
import { ApiError } from './errors.js';
import { mockRequest, mockChatEvents } from './mocks/index.js';

export { ApiError };

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(
  /\/$/,
  '',
);
export const USE_MOCKS = import.meta.env.VITE_USE_MOCKS === 'true';

const NETWORK_MESSAGE = 'Cannot reach the Sieve backend. Is it running?';

/** Turn any failed response into an ApiError. Exported for tests. */
export async function toApiError(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    // not JSON
  }
  const err = body && typeof body === 'object' ? body.error : null;
  if (err && typeof err.code === 'string' && typeof err.message === 'string') {
    return new ApiError(err.code, err.message, response.status);
  }
  return new ApiError(
    'HTTP_ERROR',
    `The server answered with an error (${response.status}).`,
    response.status,
  );
}

async function request(method, path, { json, formData } = {}) {
  if (USE_MOCKS) return mockRequest(method, path, { json, formData });
  const init = { method, headers: {} };
  if (json !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(json);
  } else if (formData) {
    init.body = formData;
  }
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1${path}`, init);
  } catch {
    throw new ApiError('NETWORK_ERROR', NETWORK_MESSAGE, 0);
  }
  if (!response.ok) throw await toApiError(response);
  const data = await response.json();
  if (data === null || typeof data !== 'object') {
    throw new ApiError('BAD_RESPONSE', 'The server sent an unexpected response.', response.status);
  }
  return data;
}

const s = (id) => `/sessions/${encodeURIComponent(id)}`;

function fileForm(file) {
  const form = new FormData();
  form.append('file', file);
  return form;
}

export const api = {
  health: () => request('GET', '/health'),
  createSession: (file) => request('POST', '/sessions', { formData: fileForm(file) }),
  createDemoSession: () => request('POST', '/sessions/demo'),
  getSession: (id) => request('GET', s(id)),
  deleteSession: (id) => request('DELETE', s(id)),
  putConfig: (id, config) => request('PUT', `${s(id)}/config`, { json: config }),
  getQuality: (id) => request('GET', `${s(id)}/quality`),
  getEda: (id) => request('GET', `${s(id)}/eda`),
  train: (id, body) => request('POST', `${s(id)}/train`, { json: body }),
  getJob: (id, jobId) => request('GET', `${s(id)}/jobs/${encodeURIComponent(jobId)}`),
  getModels: (id) => request('GET', `${s(id)}/models`),
  explainGlobal: (id) => request('GET', `${s(id)}/explain/global`),
  explainLocal: (id, rowIndex) =>
    request('POST', `${s(id)}/explain/local`, { json: { row_index: rowIndex } }),
  score: (id, file) => request('POST', `${s(id)}/score`, { formData: fileForm(file) }),
  exportReport: (id) => request('GET', `${s(id)}/export`),
};

/** Parse SSE text into [{event, data}] objects. Exported for tests. */
export function parseSse(text) {
  return text
    .split('\n\n')
    .map((block) => block.trim())
    .filter(Boolean)
    .map((block) => {
      let event = 'message';
      let data = '';
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      let parsed = {};
      try {
        parsed = data ? JSON.parse(data) : {};
      } catch {
        parsed = {};
      }
      return { event, data: parsed };
    });
}

/**
 * Send a chat message and call onEvent({event, data}) for each SSE event.
 * @param {string} sessionId
 * @param {string} message
 * @param {(evt: {event: string, data: object}) => void} onEvent
 */
export async function streamChat(sessionId, message, onEvent) {
  if (USE_MOCKS) {
    mockChatEvents().forEach(onEvent);
    return;
  }
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1${s(sessionId)}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });
  } catch {
    throw new ApiError('NETWORK_ERROR', NETWORK_MESSAGE, 0);
  }
  if (!response.ok) throw await toApiError(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const cut = buffer.lastIndexOf('\n\n');
    if (cut >= 0) {
      parseSse(buffer.slice(0, cut)).forEach(onEvent);
      buffer = buffer.slice(cut + 2);
    }
  }
  if (buffer.trim()) parseSse(buffer).forEach(onEvent);
}
