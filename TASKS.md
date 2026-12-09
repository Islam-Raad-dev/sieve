# TASKS.md: single source of truth for task status

Statuses: `NOT_STARTED, IN_PROGRESS, BLOCKED, NEEDS_REVIEW, COMPLETED, CANCELLED`.
Priorities: `MUST / SHOULD / COULD` (see docs/BRD.md). Points: 1, 2, 3, 5, 8.
Edit ONLY your own task row, inside the PR that does the work (AGENTS.md §7).

## Status Summary
Updated 2026-12-08.
- M0 foundation is merged into `main` and verified (T-010).
- On `heba.dev` with T-014 (PR #19, not merged yet): backend `pytest` 660 passed; frontend
  `npm test` 75 passed.
- Status counts: 15 COMPLETED, 8 NEEDS_REVIEW, 6 IN_PROGRESS, 18 NOT_STARTED.
- Area roles (Action Plan, capstone report Table 2): A1 Heba (team leader), A2 Azzahraa,
  A3 Islam, A4 Kareem, A5 Nataly, A6 Kefah. Task owners are in the table below.
- Open PR: #19 (`heba.dev`, T-014).
  T-002 and T-007 still say tests NOT RUN, although T-010 later ran them.

## Current Milestone
`[PROPOSED]` milestones:
| Milestone | Content | Target |
|---|---|---|
| M0 | Foundation (this bootstrap) | 2026-11-25 |
| M1 | Walking skeleton: upload → quality → Logistic Regression → ranked leads → one chat tool call | 2026-12-02 |
| M2 | Full ML + explainability | 2026-12-09 |
| M3 | Agent + dashboard | 2026-12-13 |
| M4 | Freeze, report, slides, demo | 2026-12-16 |

Current: **M1** (walking skeleton, target 2026-12-02). Done: upload
(T-006/T-008), session config (T-011), quality report (T-012), model comparison (T-023). In review: leakage +
PII (T-013), warning acknowledgement (T-014). In progress: split (T-016), Logistic Regression (T-019), scoring (T-027).
Not started: preprocessing (T-015), one real chat tool call (T-030/T-031).

## Tasks
| ID | Task | Area | Status | Priority | Depends on | Requirement IDs | Points | Owner | Reviewer | Acceptance criteria | Verification |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T-001 | Repo layout, docs, backlog | A6 | COMPLETED | MUST | none | all | 3 | UNASSIGNED | UNASSIGNED | Docs exist and match the repo | Read-through on 2026-11-25 |
| T-002 | Backend foundation: settings, thresholds, error format, logging, app factory, CORS | A6 | NEEDS_REVIEW | MUST | T-001 | NFR-006, NFR-007, NFR-012 | 3 | UNASSIGNED | UNASSIGNED | Every error uses the standard format; no key in logs/responses | `test_config.py` passed; `test_api.py` NOT RUN (FastAPI not installable) |
| T-003 | Session store on disk | A6 | COMPLETED | MUST | T-002 | FR-022, NFR-005 | 3 | UNASSIGNED | UNASSIGNED | Random IDs, traversal blocked, atomic writes, schema_version, clear corrupt/missing/expired errors | `pytest tests/test_session_store.py`: 20 passed |
| T-004 | Background job manager | A6 | COMPLETED | MUST | T-003 | FR-023 | 3 | UNASSIGNED | UNASSIGNED | Demo job runs; failures safe; restart → INTERRUPTED | `pytest tests/test_jobs.py`: 4 passed |
| T-005 | Tool registry + `inspect_dataset`, `get_job_status`; other tools as stubs | A5 | COMPLETED | MUST | T-003 | NFR-001 | 3 | UNASSIGNED | UNASSIGNED | Allowlist; invalid calls rejected; stubs → NOT_IMPLEMENTED with task ID | `pytest tests/test_tool_registry.py`: 9 passed |
| T-006 | Upload, get, delete session endpoints + 501 stubs + SSE chat stub | A1 | COMPLETED | MUST | T-002..T-005 | FR-001, FR-002, FR-022, AC-001..AC-003 | 3 | Heba | UNASSIGNED | Uploading `clean_leads.csv` returns its inspection; `empty.csv`, `malformed.csv`, non-CSV, binary, non-UTF-8 and one-column files return the standard error format; a session ID like `../x` is rejected; get/delete return 404/410/409 for missing/expired/damaged sessions; every stub endpoint returns 501 `NOT_IMPLEMENTED` | 2026-12-02 audit: one-column files now rejected (`TOO_FEW_COLUMNS`); a damaged stored dataset returns 409 `SESSION_CORRUPTED` on get, config and quality; API tests added for expired, damaged and missing sessions, binary and non-UTF-8 files. `pytest` 273 passed, 2 xfailed; ruff clean. Manual upload/error checks against the real backend passed 2026-12-02 (Heba). After syncing with `main` (PR #10, #12) on 2026-12-05: `pytest` 398 passed, 2 xfailed; `ruff check` clean. Merged in PR #15 (2026-12-06). |
| T-007 | Frontend shell, routes, API client + mock mode, shared state components, chat panel | A6 | NEEDS_REVIEW | MUST | T-001 | NFR-004, NFR-011, AC-009 | 5 | UNASSIGNED | UNASSIGNED | Every page reachable in mock mode; LLM-unavailable state shown | esbuild bundle OK; Prettier OK; `npm run lint/test/build` NOT RUN |
| T-008 | Upload page + inspection view + delete action | A1 | COMPLETED | MUST | T-006, T-007 | FR-001, FR-002, FR-022 | 3 | Heba | UNASSIGNED | Works against the real backend; dataset text shown as plain text; delete asks for confirmation and clears the session; an expired or deleted session is forgotten with a message | 2026-12-02 audit: delete now asks for confirmation; an expired or missing session ID is cleared with the backend message. `UploadPage.test.jsx` (9 tests); `npm test` 51 passed, lint and build passed. Manual check against the real backend passed 2026-12-02 (Heba: upload, reload, delete, error messages, plain-text `<script>`); confirmation dialog (cancel and OK), expired and deleted session messages, and one-column rejection re-checked by hand 2026-12-02 (Heba), all passed. After syncing with `main` on 2026-12-05: `npm test` 59 passed, lint and build passed. Merged in PR #15 (2026-12-06). |
| T-009 | Scripts, fixtures, CI, PR template, CODEOWNERS fallback | A6 | COMPLETED | MUST | T-001 | NFR-010 | 3 | Kefah | UNASSIGNED | `setup.py`, `dev.py`, `export_openapi.py` work on Windows/macOS/Linux; CI green | Merged through PR #5; CI and merge commit verified |
| T-010 | First real install and full verification of M0; pin versions; commit `docs/openapi.json` and `package-lock.json` | A6 | COMPLETED | MUST | T-002..T-009 | NFR-008, NFR-010 | 3 | Kefah | UNASSIGNED | All 9 BOOTSTRAP_PROMPT success criteria pass; exact pins in requirements; CI uses `npm ci` | `.venv311` `pip check` clean, `pytest`: 110 passed, 6 xfailed; `ruff check . ../scripts` clean; `export_openapi.py` 14 paths; `npm ci --dry-run`, `npm run lint` (ESLint + Prettier w/ `endOfLine: auto`), `npm test` (26 passed), `npm run build` passed; recorded in `PROJECT_CONTEXT.md` |
| T-011 | Session config: target, positive label, prediction moment, features, primary metric, K (`PUT /config`, Setup page) | A1 | COMPLETED | MUST | T-010 | FR-003, FR-013 | 3 | Heba | UNASSIGNED | Config saved in session.json; target validated against columns | Backend: pytest 193 passed, 4 xfailed; ruff clean. Setup page: target picked from dataset columns, positive label, confirmed features, metric, K; `SetupPage.test.jsx`; `npm test` 43 passed, lint and build passed; checked against the real backend 2026-11-30. Backend merged through PR #2, Setup page through PR #8 (2026-11-30). 2026-12-01: added optional `group_column` and `time_column` (for A2 splitting) to the config contract, validated (real column, not the target, not both; [ASSUMPTION] not in confirmed_features, to confirm with A2); `pytest` 261 passed, 2 xfailed; ruff clean. 2026-12-03 team decision: group and time columns are never combined (ARCHITECTURE D-7), as already enforced. 2026-12-07: `GET /sessions/{id}` returns the saved setup and the Setup page starts from it; `pytest` 572 passed, `npm test` 66 passed. |
| T-012 | Quality report (`GET /quality`, Quality page) | A1 | COMPLETED | MUST | T-011 | FR-004, AC-004 | 5 | Heba | UNASSIGNED | xfail tests for single_class/tiny pass | `app/data/quality.py` + `finding_codes.py`, `assess_quality` tool on `GET /quality`; single_class/tiny xfails removed; `pytest` 193 passed, 4 xfailed; ruff clean. Quality page shows column and counts per finding, re-check; `QualityPage.test.jsx`; `npm test` 43 passed, lint and build passed; checked against the real backend 2026-11-30. Merged through PR #8 (2026-11-30). 2026-12-07: the Quality page shows the setup used, confirms a re-check, skips columns left out of the model (except repeated IDs) and counts each severity; `pytest` 574 passed, `npm test` 68 passed. |
| T-013 | Leakage + PII detection | A1 | NEEDS_REVIEW | MUST | T-012 | FR-005, FR-006, AC-005, AC-006 | 5 | Heba | UNASSIGNED | Leaky and PII fixture columns flagged | Merged in PR #9 (detectors). 2026-12-05/06 follow-up (merged in PR #16): measured on seeded, frozen held-out and UCI Bank Marketing columns (`docs/detection_evaluation.md`, `scripts/evaluate_detection.py`); AC-005 now passes on the real file (`duration` high risk before the call). Recall-first leakage risk levels (high/medium WARNING, low INFO, `Finding.risk`): held-out recall 44%→100% before contact, 42%→100% after; critical-case recall 100%. Personal-data review step in Setup (`personal_data_columns`). after syncing with `main` (PR #13, #15): `pytest` 556 passed, 1 xfailed; ruff clean; `npm test` 61 passed, lint and build passed; checked in the browser 2026-12-05/06. Held-out set awaits a teammate's review. |
| T-014 | Warning acknowledgement and override recording | A1 | NEEDS_REVIEW | MUST | T-012 | FR-007 | 2 | Heba | UNASSIGNED | BLOCKER never overridable; overrides in experiment record and export | Ticks saved in the setup; `train_models` refuses BLOCKERs (`QUALITY_BLOCKED`) and unaccepted WARNINGs (`WARNINGS_NOT_ACKNOWLEDGED`); accepted warnings saved with each run and exported. 2026-12-08: `pytest` 628 passed, `npm test` 74 passed, ruff, lint and build clean; checked in the browser. In review: PR #19. After merging `main` (PR #18): `pytest` 660 passed, `npm test` 75 passed. |
| T-015 | Preprocessing pipeline (fit on train only) | A2 | NOT_STARTED | MUST | T-011 | FR-009 | 3 | UNASSIGNED | UNASSIGNED | Pipeline saved with model; no test-set fitting | pytest |
| T-016 | Leakage-aware splitting | A2 | IN_PROGRESS | MUST | T-011 | FR-010, AC-012 | 3 | Azzahraa | UNASSIGNED | Group split passes xfail test; split recorded | A2 service, prepare_run_split interface, v2 provenance and A4 row-recovery tests implemented; T-016 xfail removed. Post-sync non-pinned A2 tests: 84 passed, 1 unrelated xfailed (T-030); changed-file Ruff clean. Local exact-pin installation blocked by pandas 3.1.1 download timeouts (isolated env; pins unchanged). Pending: A1 config, A3 production wiring, A4 saved-position consumption. Exact-pinned verification via GitHub CI pending. |
| T-017 | EDA backend (Plotly JSON) | A2 | NOT_STARTED | MUST | T-011 | FR-008 | 5 | UNASSIGNED | UNASSIGNED | Matches `EdaReport` schema; no causal wording | pytest |
| T-018 | EDA page | A2 | NOT_STARTED | MUST | T-017 | FR-008 | 3 | UNASSIGNED | UNASSIGNED | Charts render; states handled | Vitest + manual |
| T-019 | Logistic Regression + baselines + ExperimentRecord, training job | A3 | IN_PROGRESS | MUST | T-015, T-016 | FR-011, FR-021 | 5 | Islam | UNASSIGNED | Record saved per run; baselines included; deterministic with seed | PR #3 merged on `main`; remains `IN_PROGRESS` while temporary A2 adapter in `backend/app/ml/contracts.py` awaits T-015/T-016 |
| T-020 | XGBoost model | A3 | IN_PROGRESS | MUST | T-019 | FR-011 | 3 | Islam | UNASSIGNED | Same split/preprocessing/seed as LR | PR #4 merged on `main`; deterministic `XGBClassifier` on same split and seed as LR with per-model unscaled pipeline and atomic run folder; remains `IN_PROGRESS` until T-015/T-016 merge |
| T-021 | Evaluation protocol incl. Precision@K | A3 | NEEDS_REVIEW | MUST | T-019 | FR-013 | 3 | Islam | UNASSIGNED | Validation-only selection; test touched once | PR #4 merged on `main`; PR-4 (`islam.dev`) updated selection to use the 50/50 validation selection split (`validation_selection`) with calibrator-aware `SingleTouchTestEvaluator` and `log_loss`; kept `NEEDS_REVIEW` pending team confirmation |
| T-022 | Calibration report and display | A3 | COMPLETED | MUST | T-021 | FR-014, FR-017 | 3 | Islam | UNASSIGNED | Shared calibrator (uncalibrated/Platt/isotonic, Platt-only <1000 cal rows); lowest selection Brier; log loss + deterministic curve; uncalibrated → relative score + limitation; calibration vs confidence UI | Merged through PR #14 (`24a0064`, CI green: backend, frontend, GitGuardian); `app/ml/calibration.py`, verified `load_calibrator` in `storage.py`, selection-set calibration wiring, and `ModelsPage.jsx` calibration curve + guide verified |
| T-023 | Model comparison endpoint + Models page | A3 | COMPLETED | MUST | T-020, T-021 | FR-015, AC-007 | 3 | Islam | UNASSIGNED | Baselines always shown | Merged through PR #12 (`d96124b`, CI green: backend, frontend, GitGuardian); `app/ml/compare.py`, `compare_models` tool on `GET /models`, `ModelsPage.jsx` + `ModelsPage.test.jsx` verified |
| T-024 | TabPFN spike incl. license, version, limits | A3 | NOT_STARTED | SHOULD | T-019 | FR-012 | 3 | UNASSIGNED | UNASSIGNED | Runs or is skipped with reason; license recorded | Spike notes in PROJECT_CONTEXT.md |
| T-025 | SHAP global + local explanations | A4 | IN_PROGRESS | MUST | T-020 | FR-016, AC-008 | 5 | Kareem | UNASSIGNED | Disclaimer always present | LR grouped SHAP supports eligible legacy and current stratified replay. New-lead factors use base LR and XGBoost log-odds or base RF class-1 probability. Historical tree explanations require verified row recovery, and calibrated LR local explanations require separate base and calibrated score fields. |
| T-026 | Explain page | A4 | NOT_STARTED | MUST | T-025 | FR-016 | 2 | UNASSIGNED | UNASSIGNED | Global + local views | Vitest |
| T-027 | New-lead scoring + ranking backend | A4 | NEEDS_REVIEW | MUST | T-020 | FR-017 | 5 | Kareem | UNASSIGNED | Schema/version checked; relative vs calibrated labelled | Multipart Score runs through the UI-only tool and validates session-local uploads against the published LR, XGBoost or RF v1.0 run. API tests verify relative and calibrated results, model selection, and artifact integrity. |
| T-028 | Score page + ranking table | A4 | NEEDS_REVIEW | MUST | T-027 | FR-017 | 3 | UNASSIGNED | UNASSIGNED | Ranking shown with factors | Score page shows backend ranks, source rows, score kinds, factors, and findings. Vitest verifies stale-result and session handling. Chrome verified two unlabeled uploads against the same trained run. |
| T-029 | Tool registry completion (wire all tools to services) | A5 | NOT_STARTED | MUST | T-012..T-027 | NFR-001, FR-020 | 3 | UNASSIGNED | UNASSIGNED | Every endpoint goes through the registry | pytest |
| T-030 | LLM input builder: field allowlist, small-group suppression, injection-safe quoting | A5 | NEEDS_REVIEW | MUST | T-005 | NFR-003, NFR-004, AC-010 | 3 | Nataly | UNASSIGNED | PII fixture values never appear | `app/agent/llm_input.py`: per-tool field allowlist (unknown tools withheld), counts below 10 suppressed, dataset text cleaned/capped inside a delimited data block, `tool_result_record`/`tool_error_record` helpers for T-031. T-030 xfail removed; `tests/test_llm_input.py` added (AC-010 on `pii_leads.csv`, raw rows dropped, injection, suppression). 2026-12-07: `pytest tests/test_llm_input.py tests/test_stub_contracts.py` 19 passed and ruff clean in an isolated env (Python 3.13, pydantic 2.13.5, pandas 3.0.5, not the exact pins); full `pytest` with pinned deps to run before the PR. [ASSUMPTION] MIN_GROUP_SIZE=10, text caps 64/400: team to confirm. |
| T-031 | LangGraph agent with at least one real tool | A5 | NOT_STARTED | MUST | T-030 | FR-020, NFR-001, NFR-002 | 5 | UNASSIGNED | UNASSIGNED | Mocked-LLM tests: invalid calls rejected, numbers only from tools | pytest |
| T-032 | Chat UI + SSE streaming | A5 | NOT_STARTED | MUST | T-031 | FR-020, AC-009 | 3 | UNASSIGNED | UNASSIGNED | Streams; unavailable state; cloud notice | Vitest |
| T-033 | Dashboard assembly | A6 | COMPLETED | SHOULD | T-023, T-028 | FR-018 | 3 | Kefah | UNASSIGNED | Overview, quality, models, features, ranking, warnings | Merged in PR #6; responsive workflow design verified; lint passed; 31 Vitest tests passed; production build passed |
| T-034 | Export/report | A6 | COMPLETED | SHOULD | T-023 | FR-019 | 3 | Kefah | UNASSIGNED | Includes warnings, overrides, limitations | Merged in PR #6; API tests 26 passed; frontend 30 passed; Ruff/lint/build passed |
| T-035 | Session auto-expiry cleanup + UI | A6 | COMPLETED | COULD | T-003 | FR-022 | 2 | Kefah | UNASSIGNED | Expired sessions deleted on start; stale browser session IDs are cleared | Targeted pytest 2 passed; frontend 26 passed; Ruff and frontend lint passed |
| T-036 | Playwright end-to-end test | A6 | NOT_STARTED | COULD | T-028 | NFR-011 | 3 | UNASSIGNED | UNASSIGNED | Full workflow on fixture | Playwright |
| T-037 | Bootstrap confidence intervals on test metrics | A3 | NOT_STARTED | COULD | T-021 | FR-013 | 2 | UNASSIGNED | UNASSIGNED | CIs reported | pytest |
| T-038 | MLflow tracking | A3 | NOT_STARTED | COULD | T-019 | NFR-008 | 2 | UNASSIGNED | UNASSIGNED | Runs logged locally | manual |
| T-039 | Demo dataset + demo fallback session | A6 | NOT_STARTED | SHOULD | T-028 | BR-001 | 2 | UNASSIGNED | UNASSIGNED | Demo works offline | manual |
| T-040 | `export_wbs` script for the team's WBS Excel template | A6 | NOT_STARTED | SHOULD | T-001 | none | 2 | UNASSIGNED | UNASSIGNED | `TBD(WBS template)` | manual |
| T-041 | Dataset download + license verification (LeadForge, UCI) | A2 | NOT_STARTED | MUST | T-001 | BRD §13 | 2 | UNASSIGNED | UNASSIGNED | Licenses verified and recorded | BRD updated |
| T-042 | Usability check with non-technical users (research question 3) | A6 | NOT_STARTED | SHOULD | T-028 | BR-001 | 2 | UNASSIGNED | UNASSIGNED | Short protocol + results | Report section |
| T-043 | Capstone report | all | IN_PROGRESS | MUST | M3 | none | 5 | UNASSIGNED | UNASSIGNED | Due 2026-12-17 | Draft in `report/SIC_AI_Capstone_Project_Final_Report_DataHolics.docx`: cover page, sections 1 and 2 filled (Heba, 2026-12-06); sections 3–6 blank; yellow highlights must be updated or confirmed before submission |
| T-044 | Slides | all | NOT_STARTED | MUST | M3 | none | 3 | UNASSIGNED | UNASSIGNED | Due 2026-12-17 | Submitted |
| T-045 | Demo rehearsal | all | NOT_STARTED | MUST | T-044 | none | 2 | UNASSIGNED | UNASSIGNED | Pitch 18–19 Dec | Rehearsed twice |
| T-046 | Random Forest model (`random_forest`, unscaled numeric pipeline) | A3 | NEEDS_REVIEW | MUST | T-019 | FR-011, FR-015 | 3 | Islam | UNASSIGNED | Deterministic `RandomForestClassifier` on shared split/seed, unscaled numeric pipeline, `class_weight="balanced"`, saved artifacts | PR-5 (`islam.dev`): deterministic `RandomForestClassifier` (`random_forest`, centralized conservative defaults in `train.py`, unscaled numeric pipeline via temporary `contracts.py` adapter pending A2 T-015, `schema_version = 1`, positive class last, shared calibration/comparison/Models page checkbox unchecked by default, `docs/openapi.json` updated). Backend `pytest` 654 passed, 1 skipped (incl. 32 new tests in `test_ml_rf_and_sufficiency.py`, 79 A2 split tests, 102 A4 tests); `ruff check . ../scripts` & changed-file `ruff format --check` clean; frontend lint, 71 Vitest tests, and build passed. A4 needs `TreeExplainer` for `random_forest`. |
| T-047 | Training-data sufficiency gate and class-imbalance handling | A3 | NEEDS_REVIEW | MUST | T-021 | FR-004, FR-011, FR-013 | 3 | Islam | UNASSIGNED | Each of train/cal/sel/test >= 20 pos & 20 neg and >= 5 distinct groups per part for group splits (else blocked with standard error); <1000 cal warning; thresholds in config; `class_weight="balanced"` (LR/RF) & `scale_pos_weight` (XGBoost), no SMOTE; ~10% positive synthetic test | PR-5 (`islam.dev`): `[ASSUMPTION]` thresholds (`min_split_class_count=20`, `min_split_groups=5`, `min_calibration_rows_warning=1000`) in `thresholds.json`/`thresholds.py`; pure `check_split_sufficiency` in `app/ml/sufficiency.py` enforced across all runtime paths (API, tool, job manager) with injectable thresholds and 1-line threshold forwarding in `state.py` (A6) and `tools/builtin.py` (A5); closed outer-split vs inner-partition 2-per-class gap in `contracts.py` using old-first group-split replay (preserving exact `origin/main` membership/order whenever valid, with alternate-fold/GSS fallback verified against `_partition_validation_group` and >= 2 groups per class in validation); train-only imbalance weights (`class_weight="balanced"` LR/RF, `scale_pos_weight` XGBoost, no SMOTE) recorded in `ExperimentRecord.class_imbalance`; PR-AUC verified next to Precision@K on Models page. Verified with 32 tests in `test_ml_rf_and_sufficiency.py` (~10% positive fixture, all per-part pos/neg/group failures, `<1000` cal warning, recorded/applied weights, and old-first group-split replay regression tests); backend `pytest` 654 passed, 1 skipped; frontend 71 passed. |

## Known Issues
- KI-1, KI-2, KI-3 (packages not installable, no `docs/openapi.json`, no exact pins): resolved
  by T-010 on 2026-11-29.
- KI-4 (the Setup page could not show a saved setup, and saving again lost
  `acknowledged_warnings`): resolved by T-011/T-012 on 2026-12-07 and T-014 on 2026-12-08.
- KI-5: `/export` still returns `quality_findings: []` (T-034).
- KI-6: `backend/app/ml/contracts.py` is a temporary A2 adapter until T-015/T-016 merge (T-019).
- KI-7: quality, leakage, and PII severities the BRD does not specify, and the two T-013
  thresholds, are `[ASSUMPTION]`; the team must confirm them (BRD section 8).
- KI-8 (AC-005's UCI `duration` case tested only on a synthetic column): resolved by the T-013
  follow-up on 2026-12-06. The real-file tests are skipped when the dataset is absent (CI).

## Immediate Next Steps
1. Review and merge PR #19 (T-014).
2. T-013: a teammate reviews the held-out leakage set.
3. T-015/T-016: preprocessing and leakage-aware split, then retire the T-019 adapter (KI-6).
4. T-027 scoring, then T-030/T-031 for the first real chat tool call to close M1.
5. Assign owners and reviewers for the remaining `UNASSIGNED` rows.
6. T-043: write report sections 3–6 and clear the yellow highlights in sections 1–2.

## Change Log
| Date | Change |
|---|---|
| 2026-11-25 | Backlog created by bootstrap (T-001). |
| 2026-11-30 | T-011 COMPLETED (backend PR #2, Setup page PR #8). |
| 2026-11-30 | T-012 COMPLETED (quality report backend + Quality page, PR #8). |
| 2026-11-30 | T-013 NEEDS_REVIEW (leakage + PII detection on `heba.dev`, PR pending). |
| 2026-11-30 | Status summary, milestone (M1), known issues, and next steps refreshed. |
| 2026-12-06 | T-043 IN_PROGRESS (report sections 1–2 drafted); status summary, milestone, known issues, and next steps refreshed. |
| 2026-12-08 | T-014 NEEDS_REVIEW (PR #19); status summary, milestone, known issues, and next steps refreshed. |
