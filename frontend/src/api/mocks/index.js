/**
 * Mock backend for VITE_USE_MOCKS=true. Each stubbed endpoint returns a realistic fixture
 * so frontend work can start before the backend part exists. Keep fixtures in sync with
 * docs/openapi.json.
 */
import { ApiError } from '../errors.js';
import config from './config.json';
import eda from './eda.json';
import explainGlobal from './explainGlobal.json';
import explainLocal from './explainLocal.json';
import exportReport from './export.json';
import health from './health.json';
import job from './job.json';
import models from './models.json';
import quality from './quality.json';
import score from './score.json';
import session from './session.json';

export const MOCK_SESSION_ID = session.session_id;

const routes = [
  ['GET', /^\/health$/, () => health],
  ['POST', /^\/sessions$/, () => session],
  ['POST', /^\/sessions\/demo$/, () => session],
  ['GET', /^\/sessions\/[^/]+$/, () => session],
  ['DELETE', /^\/sessions\/[^/]+$/, () => ({ session_id: MOCK_SESSION_ID, deleted: true })],
  ['PUT', /^\/sessions\/[^/]+\/config$/, () => config],
  ['GET', /^\/sessions\/[^/]+\/quality$/, () => quality],
  ['GET', /^\/sessions\/[^/]+\/eda$/, () => eda],
  ['POST', /^\/sessions\/[^/]+\/train$/, () => ({ ...job, status: 'QUEUED', progress: 0 })],
  ['GET', /^\/sessions\/[^/]+\/jobs\/[^/]+$/, () => job],
  ['GET', /^\/sessions\/[^/]+\/models$/, () => models],
  ['GET', /^\/sessions\/[^/]+\/explain\/global$/, () => explainGlobal],
  ['POST', /^\/sessions\/[^/]+\/explain\/local$/, () => explainLocal],
  ['POST', /^\/sessions\/[^/]+\/score$/, () => score],
  ['GET', /^\/sessions\/[^/]+\/export$/, () => exportReport],
];

export async function mockRequest(method, path) {
  const match = routes.find(([m, re]) => m === method && re.test(path));
  await new Promise((resolve) => setTimeout(resolve, 150));
  if (!match) throw new ApiError('NOT_FOUND', 'Not found (mock).', 404);
  return structuredClone(match[2]());
}

export function mockChatEvents() {
  return [
    { event: 'status', data: { llm_available: false, reason: health.llm.reason } },
    { event: 'message', data: { text: 'Chat is not implemented yet (T-031).' } },
    { event: 'done', data: {} },
  ];
}
