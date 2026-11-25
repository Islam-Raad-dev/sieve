import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, api, parseSse, toApiError } from './client.js';

afterEach(() => vi.unstubAllGlobals());

describe('toApiError', () => {
  it('maps the backend error format', async () => {
    const res = new Response(
      JSON.stringify({ error: { code: 'SESSION_NOT_FOUND', message: 'Gone.' } }),
      { status: 404 },
    );
    const err = await toApiError(res);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe('SESSION_NOT_FOUND');
    expect(err.message).toBe('Gone.');
    expect(err.status).toBe(404);
  });

  it('falls back to a generic message for non-JSON errors', async () => {
    const err = await toApiError(new Response('<html>oops</html>', { status: 502 }));
    expect(err.code).toBe('HTTP_ERROR');
    expect(err.message).not.toContain('<html>');
  });
});

describe('api', () => {
  it('reports a friendly error when the backend is unreachable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(api.health()).rejects.toMatchObject({ code: 'NETWORK_ERROR', status: 0 });
  });

  it('encodes session IDs in the path', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response('{}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    await api.getSession('../x');
    expect(fetchMock.mock.calls[0][0]).toContain('/sessions/..%2Fx');
  });
});

describe('parseSse', () => {
  it('parses events and JSON data', () => {
    const events = parseSse(
      'event: status\ndata: {"llm_available": false}\n\nevent: done\ndata: {}\n\n',
    );
    expect(events).toEqual([
      { event: 'status', data: { llm_available: false } },
      { event: 'done', data: {} },
    ]);
  });
});
