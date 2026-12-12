/**
 * Test helper: an `api` object that answers from the mock fixtures (same data as
 * VITE_USE_MOCKS=true). Use with vi.mock('<path>/api/client.js', ...).
 */
import { vi } from 'vitest';
import { ApiError } from '../api/errors.js';
import health from '../api/mocks/health.json';
import session from '../api/mocks/session.json';
import config from '../api/mocks/config.json';
import quality from '../api/mocks/quality.json';
import eda from '../api/mocks/eda.json';
import job from '../api/mocks/job.json';
import models from '../api/mocks/models.json';
import explainGlobal from '../api/mocks/explainGlobal.json';
import explainLocal from '../api/mocks/explainLocal.json';
import score from '../api/mocks/score.json';
import exportReport from '../api/mocks/export.json';

export function makeMockApi() {
  const ok = (data) => vi.fn(async () => structuredClone(data));
  return {
    health: ok(health),
    createSession: ok(session),
    createDemoSession: ok(session),
    getSession: ok(session),
    deleteSession: ok({ session_id: session.session_id, deleted: true }),
    putConfig: ok(config),
    getQuality: ok(quality),
    getEda: ok(eda),
    train: ok(job),
    getJob: ok(job),
    getModels: ok(models),
    explainGlobal: ok(explainGlobal),
    explainLocal: ok(explainLocal),
    score: ok(score),
    exportReport: ok(exportReport),
  };
}

export { ApiError, session as mockSession };
