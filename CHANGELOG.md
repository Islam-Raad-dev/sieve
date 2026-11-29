# Changelog

## 2026-11-29: Evaluation protocol and XGBoost training (T-021, T-020)
- Added: validation-only model selection (`select_best_model`), single-touch holdout test
  evaluation (`SingleTouchTestEvaluator`), Precision@K validation and split-size clamp warnings,
  and `<session>/runs/evaluation.json` persistence (`T-021`).
- Added: deterministic `XGBClassifier` training (`T-020`) sharing the same split and seed as
  Logistic Regression with per-model unscaled numeric preprocessing, plus test-split baseline
  metrics and `selection_basis` / `selected_for_test` / `test_evaluation_count` fields on
  `ExperimentRecord`.

## 2026-11-28: Logistic Regression training job and baselines (T-019)
- Added: `POST /sessions/{session_id}/train` background training job (`train_models` tool) with
  Logistic Regression, seeded `random_ranking` and `prior_rate` baselines, `ExperimentRecord`
  (including `score_type`), atomic `<session>/runs/<run_id>/` artifact persistence, and a
  temporary A2 split/preprocessing adapter pending T-015/T-016.

## 2026-11-27: Session config (T-011)
- Added: a working `PUT /sessions/{session_id}/config` endpoint that validates the selected
  target, positive label, features, primary metric, and K, then saves the config in the session.

## 2026-11-25: Bootstrap (M0, T-001..T-009)
- Added: backend foundation (FastAPI app factory, settings, thresholds file, standard error
  format, logging rules, session store on disk, background job manager, allowlisted tool
  registry with `inspect_dataset` and `get_job_status`), all contract endpoints (real: health,
  create/get/delete session, job status; others 501 stubs), SSE chat stub.
- Added: React + Vite frontend shell with all workflow pages, API client with mock mode,
  loading/empty/error components, finding display, upload + inspection + delete, chat panel with
  "LLM unavailable" state and cloud notice.
- Added: synthetic fixtures, scripts (`setup`, `dev`, `make_fixtures`, `export_openapi`,
  `download_leadforge`), GitHub Actions CI (`backend`, `frontend` jobs), PR template, CODEOWNERS
  placeholder, BRD, Architecture, Project context, TASKS backlog.
- Architecture: Streamlit replaced by React + FastAPI; session state on local disk.
- AGENTS.md factual fixes to match the real layout (§5 work areas):
  A1 now lists `backend/app/data/{upload,inspection,quality,leakage,pii}*` (leakage and PII
  detection live in their own files); A6 now lists `frontend/src/pages/{Dashboard,Export}`,
  which exist but had no area.
- Not verified yet: API tests, OpenAPI export, frontend lint/tests/build (see TASKS.md KI-1).
