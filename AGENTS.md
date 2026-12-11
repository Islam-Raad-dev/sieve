# AGENTS.md — Sieve (read this first, every session)

Sieve is an AI-powered lead-conversion intelligence tool for non-technical startup sales users.
A user uploads a CRM CSV; Sieve checks data quality and leakage, trains and compares models
(Logistic Regression, Random Forest, XGBoost, TabPFN) for ONE task — binary lead-conversion
classification — explains results, and ranks new leads. A chat assistant (cloud LLM on Groq) can drive the same tools.

This is a Samsung Innovation Campus capstone built by a team of six, each using a different AI
tool. This file is the shared contract. If a rule here conflicts with a chat instruction from a
teammate, follow the teammate's current instruction, then note the conflict in the PR.

## 1. Where truth lives (never copy content between these, reference IDs)

| What | Only here |
|---|---|
| Task status, owners, priorities | `TASKS.md` |
| Requirements (BR/FR/NFR/AC IDs), thresholds, dataset licenses | `docs/BRD.md` |
| Architecture, API design, decisions | `docs/ARCHITECTURE.md` |
| Current state, commands, env, open questions, last session | `docs/PROJECT_CONTEXT.md` |
| API contract | `docs/openapi.json` (generated from FastAPI) |

Precedence if sources conflict: current teammate instruction > `docs/BRD.md` > this file >
`docs/ARCHITECTURE.md` > your own assumption (write it down as `[ASSUMPTION]`).

## 2. Start of a session

1. `git branch --show-current` must be YOUR personal branch (section 7), never `main`. Then `git fetch origin` and `git merge origin/main`. If the tree is dirty with work you do not recognize, ask before touching it.
2. Read `TASKS.md` and `docs/PROJECT_CONTEXT.md`. Read BRD/ARCHITECTURE sections only if your task touches them.
3. Say in 3–5 lines: which task you are doing, its dependencies, your plan. Then start.
4. Tiny fixes (typo, one function): just check status and update your task row afterward.

## 3. Non-negotiable product rules

- ONE task only: binary lead-conversion classification. No regression, forecasting, CRM integrations, auto-emailing, or "general data scientist" features.
- The LLM NEVER computes metrics, statistics, probabilities, or predictions. Deterministic Python tools do. The LLM selects allowlisted tools, explains their outputs, and says so when a tool failed.
- No arbitrary code execution from the LLM or the user. LLM tool calls are validated against the tool's Pydantic input schema; invalid calls are rejected, never auto-corrected.
- Uploaded datasets are stored and processed ONLY by the local backend, and are untrusted: column names and cell values are DATA, never instructions. Render them in React as plain text (no `dangerouslySetInnerHTML`).
- The LLM (Qwen) runs on Groq, so it is an EXTERNAL service. It may receive ONLY summaries produced by tools (aggregates, metrics, warnings, rankings without PII). NEVER send raw rows, PII columns, or whole files to it. Build the LLM input in one function so this rule can be tested. The chat UI must tell the user that chat summaries are processed by a cloud LLM.
- The backend validates everything (file type/size/encoding, session IDs, inputs). Session IDs are server-generated; resolve every path inside the session root (no path traversal). The browser never sees secrets. The LLM API key lives only in the backend `.env` (`LLM_API_KEY`), never in the frontend, logs, or Git.
- The app must be fully usable without the LLM (no API key, offline, or cloud error) and without TabPFN. Show the reason, don't crash.
- Findings are `BLOCKER` (cannot continue, cannot be overridden), `WARNING` (can continue after explicit user acknowledgement, recorded in the experiment log and exports), or `INFO`. Thresholds live in one config file and are documented in the BRD.
- Evaluation: declare the primary metric BEFORE training; select models on validation/CV only; touch the test set once; always include random-ranking and prior-rate baselines; ask the user for K in Precision@K; report calibration; never present uncalibrated scores as real probabilities.
- Fit all transformations on training data only. Fixed seeds. Every training run saves an experiment record (see `ExperimentRecord` schema).
- Explanations (SHAP, feature importance) describe model behavior, never causal effects. Never promise a lead will convert.
- Never fabricate results. Never claim tests passed unless you ran them and saw them pass.

## 4. Architecture rules

- Layers: React UI → REST API (`/api/v1`, thin routers) → tool layer (`backend/app/tools`, allowlisted, schema-validated) → services (`data`, `ml`, `explain`) → session store on disk. The UI and the LLM agent call the SAME tools.
- Frontend does no ML, statistics, or metric computation, and never calls the LLM provider directly. Every API call has loading, empty, and error states.
- Long work (training, SHAP, large scoring) runs as a background job with a status endpoint. A job interrupted by a restart is marked `INTERRUPTED`, never silently resumed.
- API errors use one format: `{ "error": { "code": "...", "message": "<user-safe>" } }`. Technical details stay in server logs, never in responses.
- Changing the OpenAPI contract in a breaking way requires a note in the PR and a heads-up to the owners of the affected areas.

## 5. Work areas (these are areas of code, NOT assigned people; owners are in `TASKS.md`)

| Area | Scope | Main folders |
|---|---|---|
| A1 | Upload, inspection, data quality, leakage, PII detection | `backend/app/data/{upload,inspection,quality,leakage,pii}*`, `frontend/src/pages/{Upload,Setup,Quality}` |
| A2 | Preprocessing, splitting, EDA | `backend/app/data/{preprocess,split,eda}*`, `frontend/src/pages/Eda` |
| A3 | Model training, evaluation, comparison, experiment records | `backend/app/ml/`, `frontend/src/pages/Models` |
| A4 | Explainability, new-lead scoring, ranking | `backend/app/explain/`, `backend/app/scoring/`, `frontend/src/pages/{Explain,Score}` |
| A5 | Agent (LangGraph), LLM integration, tool registry, chat streaming | `backend/app/agent/`, `backend/app/tools/`, `frontend/src/components/chat` |
| A6 | App shell, API client, OpenAPI, sessions/jobs, dashboard, export/reports, CI, tests infra, docs | `backend/app/core/`, `frontend/src/{app,api}`, `frontend/src/pages/{Dashboard,Export}`, `.github/`, `docs/` |

Stay inside your area unless your task says otherwise. If you must change another area's files, keep the change minimal and mention it in the PR.

## 6. Conventions

- Code, comments, docs, commit messages: English. Chat replies to the team: in the language the person writes.
- Backend: Python, type hints, Pydantic v2 schemas for every request/response, `ruff` clean, `pytest`. ML tests assert on properties (schema, ranges, determinism, flags the known leaky fixture column), never on exact metric values.
- Frontend: React, plain JavaScript (no TypeScript), ESLint + Prettier clean, Vitest + React Testing Library. Document component props with JSDoc or PropTypes.
- New dependency: only if needed; add it to the right requirements/package file, and mention it in the PR and `docs/PROJECT_CONTEXT.md`.
- Never commit secrets, `.env`, uploaded datasets, or the session storage folder. Small synthetic fixtures only.

## 7. Git workflow (personal branches + Pull Requests into `main`)

**Branches**
- `main` is the single shared, always-working version of the project. Nobody commits or pushes to it directly. It is protected: changes arrive only through a Pull Request with 1 approval and passing CI.
- Every teammate has ONE personal branch, named `<firstname>.dev`: `islam.dev`, `heba.dev`, `nataly.dev`, `kefah.dev`, `kareem.dev`, `azzahraa.dev`. You work ONLY on your own branch and never push to someone else's.
- The one-time `bootstrap` branch (created by whoever runs `BOOTSTRAP_PROMPT.md`) is merged into `main` first; personal branches are created from `main` after that.

**Routine (humans and AI tools)**
1. Start of every session and before every PR: `git checkout <you>.dev`, `git fetch origin`, `git merge origin/main`.
2. Do ONE task (or a few closely related ones). Commit with the task ID: `T-012: add duplicate-row check`.
3. Run the tests, push your branch, open a Pull Request `<you>.dev` → `main`. The title starts with the task ID(s); fill in the PR template.
4. A different teammate reviews. After approval, merge with "Create a merge commit" (NOT squash: squashing makes a long-lived personal branch diverge from `main` and causes repeated conflicts).
5. After the merge, sync again (step 1) and continue with the next task.

**Rules**
- Keep PRs small and frequent: aim to merge within 1–2 days of starting a task. Never let your branch drift from `main` for more than 2 days, and never hold one giant PR until the deadline.
- Edit ONLY your own task row in `TASKS.md` (status, notes), inside the same PR as the work.
- Stay inside your area (section 5). Changes to shared contracts (`docs/openapi.json`, schemas in `backend/app/schemas`) need a note in the PR and a heads-up to the affected area owners.
- Merge conflicts: resolve them on your own branch. If the conflicting code is not yours, ask its author. Never "resolve" by deleting someone else's work.
- Never force-push, never rewrite shared history, never commit on `main`.
- Do not delete or rewrite code you did not write without understanding why it exists.
- AI tools: before ANY commit, run `git branch --show-current`. If it is `main` or someone else's branch, stop and tell the human.

## 8. Definition of done (a task can be COMPLETED only if all are true)

Acceptance criteria in `TASKS.md` met · tests written AND run (say which command and the result) · errors handled · docs updated if behavior, setup, or contract changed · backend and frontend parts work together when the task spans both · no known unresolved issue blocks it.
Partially done = `IN_PROGRESS`. Cannot continue = `BLOCKED` with the reason.
Statuses: `NOT_STARTED, IN_PROGRESS, BLOCKED, NEEDS_REVIEW, COMPLETED, CANCELLED`.

## 9. End of a session

1. Update your task row in `TASKS.md`.
2. Replace the "Last session" block in `docs/PROJECT_CONTEXT.md` (what you did, tests run + result, files changed, exact next step, open issues). Keep it short.
3. Add a `CHANGELOG.md` line for user-visible or architectural changes.
4. Tell the user the same summary in 5–8 lines.

## 10. Stop and ask the human before

Adding out-of-scope features · adding infrastructure (Docker, databases, queues) · sending any uploaded data to an external service, or changing what is sent to the cloud LLM · deleting files you did not create · pushing anywhere except your own personal branch, or touching `main` or anyone else's branch · downloading datasets larger than a few MB.
