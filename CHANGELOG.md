# Changelog

## 2026-12-17: Project marked complete
- Docs: the team leader confirmed the project complete. All open tasks in `TASKS.md` are
  COMPLETED; T-038 (MLflow) is CANCELLED.

## 2026-12-17: Chat never receives withheld EDA results (T-030 follow-up)
- Fixed: the chat LLM input now releases EDA numbers, insights and limitations only when the
  analysis status is exactly `available`. Suppressed, unavailable, missing or unknown status
  sends only the status and a fixed "withheld" note (fail closed). Raw rows, provenance and job
  payloads were already excluded and still are.
- Verified: A2 disclosure gate `tests/acceptance/eda_cloud_contract.py` 4 passed (3 failed before).

## 2026-12-16: A2 reusable Full snapshot and identity handoff
- Extract shared Full content and canonical binding without changing saved-run fields
  or public contracts. Recover/materialize exact membership and return detached results
  to A3 with explicit current-reference consistency checks; no active lifecycle authority.
- Full backend: 2011 passed, 16 skipped, including 121 snapshot cases. Production locking,
  operator policy, publication authority and cloud projection remain separate approvals.

## 2026-12-16: A2 membership-based PreparedSplit materialization (T-017)
- Share the existing constructor between preparation and an internal non-authoritative
  restoration seam. Preserve exact saved outer/inner membership, class semantics and A3
  contracts; detached input containers and clear construction-compatibility errors.
- No split regeneration, saved-reader replacement, cohort locking, schema or API changes.
- Fresh pinned verification: 1890 backend passed, 16 optional/environment skips; 98 new
  materialization cases. Ruff, formatting, whitespace and OpenAPI parity passed.

## 2026-12-16: A2 inactive cohort UI and synthetic acceptance demonstration
- Prepare bounded explicit-action/status UI and exact-reference EDA rendering behind an
  optional injected client; production routing/API and fail-closed disclosure unchanged.
- Add synthetic real-tool workflow/export CLI with standalone aggregate Plotly HTML.
- Fresh backend 1799 passed/16 skipped; frontend 126 passed. Conditional combined backend
  2226 passed/21 skipped. Explicit offline A5 release gate fails 3 cases, passes 1; A5
  adoption is required before production disclosure. No provider requests are sent.
- T-017/T-018 remain IN_PROGRESS; independent review/approved lifecycle still required.

## 2026-12-16: A2 submission verification and EDA page release states
- Hide unreleased EDA figures/insights and show explicit empty states; preserve actual
  HTTP 422 and fail-closed production disclosure behavior.
- Verify real upload-to-trained-Full-artifact, Train-only preprocessing and saved Train
  EDA/Plotly composition across all strategies; document external lifecycle/A4 blockers.
- Fresh backend: 1795 passed, 16 skipped; frontend: 99 passed. No dependency or API changes.
- Conditional isolated PR #37/#40 reconciliation: 2101 backend passed, 21 skipped;
  110 frontend passed. This result does not publish or approve those integration changes.

## 2026-12-16 — A4 release scope and documentation closure (T-025–T-028)

- PR #37 merged the core Score and Explain implementation. The team accepted training,
  evaluation, scoring and ranking for Logistic Regression, Random Forest, XGBoost and TabPFN v2.
  The first three support Global and Local SHAP and Score factors where available. TabPFN reports
  explicit SHAP and factor unavailability.
- Commit `a216234` adds a neutral TabPFN Explain state with a Models link and PriorLabs attribution
  and license, plus the App test-harness compatibility fix. Chrome verified the state and Models
  navigation, TabPFN scoring with a reused fitted artifact, and Logistic Regression Global and
  Local SHAP. The browser check issued zero training or model-selection writes.
- H7-B.5 passed 2,015 backend tests with 21 skips on `7327154`. H8-B.1 passed 113 frontend tests,
  ESLint, Prettier and the production build on the exact lockfile before `a216234` was committed.
- Historical TabPFN SHAP and KV-cache experiments and the native feature ablation study are
  complete for this release. The team retained the native `fit_preprocessors` scoring path.
  KV-cache and feature ablation stay outside production scope.
- Native Full TabPFN with a naturally selected saved calibrator and ordinary Windows job polling
  remain open. Cross-platform and live-agent verification remain limited. Exact duplicate
  equality covers byte-identical dense transformed rows within one scoring operation. A2 and A6
  integration and independent review of this documentation closure are separate gates.
## 2026-12-16: Cohort training lifecycle review follow-up (T-048)

- Training requests now return a queued Job before waiting on the shared heavy-operation lock;
  cohort preparation and lifecycle transitions run in the background job.
- Concurrent duplicate heavy jobs are reserved atomically, so a rejected request cannot roll
  back the active cohort state.
- Train requests without an explicit seed reuse the active locked cohort's seed and membership.
- Queued Train jobs now bind to the expected cohort revision at submission time, reject explicit
  conflicting seeds upfront, and reject stale revisions in the deferred worker without modifying
  the active cohort.
- Excluded `cohort_*` directories from legacy run resolution in `backend/app/scoring/loader.py`
  so Explain, Score, and Dashboard return 422 `VALIDATION_ERROR` after locking a cohort before
  training.

## 2026-12-16: Versioned cohort locking and heavy-operation guard (T-017/T-018, T-048)

- Added an explicit pre-training cohort lock with immutable split artifacts, manifest revisions,
  atomic activation, restart recovery, and API-visible session states.
- EDA can now run from the locked Full split before training; production training reloads and
  verifies that same split rather than generating new memberships.
- Kept chart and cell-aggregate release suppressed for real or unverified uploads. Added the
  configurable synthetic-demo minimum of five; no user-provided flag can activate it.
- Serialized direct EDA, cohort locking, Score, SHAP, and background training through the shared
  process-wide heavy-operation lock.

## 2026-12-16: A4 release verification (T-025 through T-028)

- Restored the isolated WBS dependency and completed a standalone local backend run
  with 2,015 passed and 21 skipped. Ruff lint and OpenAPI parity passed.
- Verified 104 frontend tests, ESLint, Prettier, and the production build on the lockfile.
- Verified offline CPU TabPFN scoring and native relative-score reload. A6's Windows
  job-store race reproduced with ordinary polling. Chrome completed the downstream
  workflow after delaying the first status request.

## 2026-12-16: A4 Explain and Score review fixes (T-025 through T-028)

- Render unavailable local base-model output with the existing placeholder. Numeric zero keeps
  its four decimal places.
- Reject duplicate scoring DataFrame column names and preserve primary upload failures when
  removing a temporary file fails.
- Verify naturally selected calibration and exercise saved isotonic with a separate Full-run fixture.

## 2026-12-16: A4 duplicate scoring and TabPFN test isolation (T-027)

- Give byte-identical dense transformed rows equal raw and final scores within a batch.
  Retain every uploaded lead and rank exact score ties in source-row order.
- Run the all-skipped TabPFN selection cases with a dedicated empty checkpoint cache, including
  on machines with genuine v2 weights available.

## 2026-12-15: A2 identity canonicalization review follow-up (T-017)
- Normalize float signed zero and validated numeric negative-label aliases in identity
  payloads; retain exact text/boolean class semantics and reject blank version tags.
- Verify approved EDA selection changes only analysis identity; preserve meaningful role
  order and ignore incidental approval-list ordering. Artifact/API serialization unchanged.
- Separate Draft follow-up: `a2/identity-canonicalization-fixes` from main `9571213`.
  PR #38 remains merged; production lifecycle/disclosure integration is not included.
- Fresh final-candidate verification: exact-pinned backend 1792 passed / 16 skipped,
  zero failures. Includes 861 A2/A3 and 51 API/tool cases; OpenAPI, Ruff, formatting and
  whitespace checks passed. No dependency, artifact schema or public API changes.

## 2026-12-15: Reconcile A2 PR #38 with latest main (T-017)
- Preserved the A2 recovery/identity guarantees and all merged chat-streaming changes.
  Combined both changelog entries; no implementation, API or artifact contract changed.
- Verified on exact pins: backend 1686 passed, 16 skipped, no failures; included 755 A2/A3
  compatibility and 51 API/tool cases. OpenAPI, Ruff, formatting and whitespace checks passed.

## 2026-12-14: Verified Full Train recovery and analysis identities (T-017)
- Reused one validated CSV snapshot for exact saved Train recovery; optional caller frames
  receive the complete native Full validation on a defensive copy, followed by a byte recheck.
- Preserved artifact schemas, atomic writes, historical readers and current EDA API behavior.
  Added 162 recovery/EDA composition cases with mandatory native Full-reader coverage.
- Added separate versioned CohortIdentity/EDAAnalysisIdentity primitives and a verified
  saved-Full adapter. Saved thresholds, ordered membership and explicit caller version tags
  bind exact Train rows to the existing EDA core without introducing a pre-training lifecycle.
- Verified with 17 exact dependency pins: full backend 1673 passed, 16 skipped; the A2/A3
  compatibility subset passed 755 cases and API/tool contracts passed 51. Ruff/format passed.
  T-017 remains IN_PROGRESS; production identity/lifecycle and disclosure adoption are pending.

## 2026-12-13 — A4 production PR verification (T-025–T-028)

- Reviewed four-model Score and three-model SHAP delivery against the merged A3 contract.
  TabPFN Explain and SHAP factors remain unavailable. Native `fit_preprocessors` scoring is
  supported, with TabPFN attribution and KV-cache evaluation planned separately.

## 2026-12-13 — A4 production T-015 and Full provenance (T-025–T-028)

- Score and historical Explain load the published A3 model through the matching fitted T-015
  policy and lineage. The legacy ColumnTransformer and both LR replay families remain supported.
- Declared Full runs require a consistent marker, complete split artifact, and matching dataset,
  label and counts. Explain reuses verified outer validation rows in their saved order.
- TabPFN Score accepts native fitted DataFrame inputs in `fit_preprocessors` mode. TabPFN
  attribution and production KV-cache activation remain H6 work.

## 2026-12-12 — A4 consumer foundations (T-025–T-028)

- Historical Explain reconciles saved Full provenance with the fitted run while using the
  original outer validation order.
- Score and Explain share the training process lock. Shared inference validates fitted T-015
  dense and native DataFrame output in isolated consumer tests. Production adoption awaits A3.

## 2026-12-13: Chat answers stream word by word (T-032)
- Added: the chat answer appears piece by piece while the assistant writes it, in one answer
  bubble, with "Thinking…" until the first words arrive.
- Added: hidden reasoning text and Markdown marks are removed while streaming, even when split
  across pieces.
- Changed: each SSE `message` event is now a piece of the answer to append, not a whole message.

## 2026-12-12: A3 integration of T-015/T-016, fit_mode, bootstrap CIs, and legacy_compat (PR #34, A3-only)
- Added: A3 production wiring of A2 T-016 Full Level 60/10/10/20 splits and A2 T-015 model-specific `ModelPreprocessor` (`preprocessing_version`, `preprocessing_metadata`, `output_representation`, `categorical_indices`), TabPFN `fit_mode` persistence, additive `RunMetadata` fields (`dataset_fingerprint`, `split_class_balance`), `evaluation.json` selected-run candidate invariants, and `docs/A3_ARTIFACT_CONTRACT.md`.
- Added: durable `split_level` discriminator (`"full"` | `"outer"` | `null`) in `RunMetadata` and `ExperimentRecord`, persisted as `"full"` on verified Full runs and enforced by `verify_run_split_level` (rejecting mismatches and Full runs with stripped Full split fields while keeping historical outer-only runs compatible).
- Added: T-037 deterministic 95% bootstrap confidence intervals on single-touch holdout test metrics (`SingleTouchTestEvaluator`, additive `ModelResult.test_confidence_intervals` in `docs/openapi.json`, and `ModelsPage.jsx` display).
- Changed: deprecated legacy LR helpers relocated to `app.ml.legacy_compat` with re-exports in `app.ml.contracts` and preserved `StringCategoryCaster.__module__ = "app.ml.contracts"` for joblib reload compatibility; non-A3 A4/A5/A6 changes reverted to `main` after review.

## 2026-12-12: Connect saved-cohort EDA core and add status-safe frontend states
- Added: Azzahraa's cohort-bound EDA core is now the active T-017 implementation.
- Added: successful training records `active_eda_cohort`; config changes invalidate it.
- Added: `run_eda` adapter validates the active split and dataset, loads saved train rows,
  calls the A2 core, and returns additive available/suppressed/unavailable status fields.
- Updated: frontend EDA no longer renders suppressed/unavailable rates as zero.
- Verified: 1219 backend tests passed, 17 skipped; 84 frontend tests passed; Ruff, lint,
  formatting and production build passed.

## 2026-12-10: Full Level leakage-aware partitions (T-016, integration pending)
- Added: opt-in A2 Full Level 60/10/10/20 splitting, preserving the original outer
  validation cohort for SHAP. Inner group assignment is single-pass; chronological cuts
  use timestamps and proportions, keep ties together, and never search target labels.
- Added: exact duplicate isolation across all four effective partitions, including
  calibration vs selection, with actual encoded class/group counts and configurable
  operational minimums from the existing thresholds. No global 1,000-row requirement.
- Extended: internal schema v2 split artifacts with paired calibration/selection positions,
  Full diagnostics and the operational threshold snapshot. Historical v2 recovery remains
  supported; missing inner membership is never regenerated and old files are not rewritten.
- Added: one-pass preparation/provenance for multiple A3 run IDs and exact four-partition
  recovery. A3/A4 production wiring remains pending; Basic Level and T-015 are unchanged.
- Fixed: failed split-artifact writes remove only empty directories created by that save,
  preserving existing directories/files, concurrent valid artifacts and the original error.
- Verified: frozen main-reference outer membership, exact 19/20 class and 4/5 group
  boundaries, odd validation sizes, unequal groups and atomic-write failure recovery.
## 2026-12-12: A6 export and independent EDA integration work
- Fixed: report export now uses saved `evaluation.json` model selection and selection basis, and does
  not infer a selected model when authoritative evaluation is missing.
- Added: Random Forest to the frontend mock model contract.
- Added: independent aggregate EDA calculations, Plotly chart specifications, explicit cohort/provenance
  fields, PII exclusion, and missing-value/small-group handling hooks. API wiring remains blocked on
  the team-approved split/cohort and config-hash contracts.

## 2026-12-12: Serialize heavy backend operations (T-048)
- Added: heavy job kinds share a process-wide lock; training is registered as heavy, and direct
  expensive operations can use `JobManager.heavy_operation()` to share the same lock.
- Documented: heavy-operation serialization and the requirement for future SHAP/scoring callers
  to use the shared guard.
- Verified: backend `pytest` 751 passed, 15 skipped; `ruff check .` and changed-file format check passed.

## 2026-12-11: Team decisions on A3 tasks and thresholds
- Docs: BRD §8 lists the four A3 training thresholds (`calibration_isotonic_min_rows`,
  `min_split_class_count`, `min_split_groups`, `min_calibration_rows_warning`).
- Docs: BRD FR-012 is now MUST: TabPFN is a core model, still skipped with a reason when it is
  unavailable or over its limits. T-024 is MUST. AGENTS.md no longer calls it optional,
  lists Random Forest, and says the chat LLM runs in the cloud on Groq.
- Docs: T-021 is COMPLETED; T-037 and T-038 are deferred until
  after the 17 Dec submission.

## 2026-12-11: Widen TabPFN AppError re-raise and refresh A3/project status docs (T-019, T-020, T-024, T-046)
- Fixed: widened `train_tabpfn_run` exception re-raise in `backend/app/ml/train.py` from `ValidationFailed` to `AppError` so `SessionCorrupted` and `SessionExpired` propagate instead of being swallowed as `TabPFNSkippedError`; added unit test coverage in `backend/tests/test_ml_tabpfn.py`.
- Updated: refreshed stale status summary and A3 task rows in `TASKS.md` (recording PR #27, exact remaining PR #25/PR #26/joint A3-A4 compatibility checks, accurate `kareem.dev` A4 status and Legacy LR Replay retention of `temporary_prepare_split`, and `proposed: defer, pending team confirmation` notes on T-037/T-038) and refreshed the top `Current status` and `Last session` blocks in `docs/PROJECT_CONTEXT.md`.
- Verified: backend `pytest` 749 passed, 12 skipped (`tests/test_ml_tabpfn.py` 14 passed); `ruff check . ../scripts` and `ruff format --check` clean; `scripts/export_openapi.py` zero diff (14 paths); frontend `npm run lint`, `npm test` (11 files, 82 passed), and `npm run build` passed.

## 2026-12-11 — A4 synchronization (T-025 through T-028)

- Integrated the merged export findings, training publication rollback, and Groq agent changes.
- Score and historical Explain remain available through the UI. Their tools remain UI-only.

## 2026-12-10 — A4 production split provenance (T-025 through T-028)

- Score and Explain validate declared run-bound split references and reject unpublished marked
  runs during implicit selection.
- Historical Explain uses the saved outer validation order for marked runs. Eligible markerless
  LR runs can still replay when their split file is absent. If LR factor recovery fails, Score
  keeps the ranking and reports unavailable factors.

## 2026-12-10 — A4 TabPFN v2 scoring (T-025 through T-028)

- Score now ranks new leads using the published fitted TabPFN v2 run, its saved preprocessing,
  and any run-bound Platt or isotonic calibration. Self-contained CPU artifacts can score offline.
- The Score page displays TabPFN attribution and the unavailable-factor finding. Global and local
  Explain return a clear unavailable response for a selected TabPFN run.

## 2026-12-10 – 2026-12-11: A3 publish-phase hardening and wrapped split-builder fix (T-019, T-020, T-024, T-046)
- Fixed: replaced bare callable-identity detection (`split_builder is prepare_split`) in `backend/app/ml/train.py` with `_resolve_a2_split_builder`, unwrapping `functools.partial`, `__wrapped__` (`functools.wraps`), and `unittest.mock` `_mock_wraps` wrappers and forwarding compatible bound keyword arguments (such as `ratios`) to `prepare_run_split` so wrapped A2 split builders persist `runs/<run_id>/split.json` and record `split_artifact_ref`.
- Added: final raw-byte dataset fingerprint recheck (`_verify_dataset_unchanged`) in `train_models_job` right after run artifact serialization and before publishing `baselines.json` and `evaluation.json`, rejecting mid-publish dataset edits before any evaluation summary is written.
- Added: best-effort rollback (`best_effort_remove_paths` with explicit newly created directory tracking and `best_effort_restore_bytes` in `backend/app/ml/storage.py`) across `save_run_artifacts` and the `train_models_job` publish phase (plus pre-write calibrator validation in `save_run_artifacts` and non-masking temp-file cleanup in `atomic_write_joblib`), removing newly created files and newly created empty run directories (including after a failed first `split.json` replace) and restoring prior `baselines.json` bytes if retraining fails while publishing `evaluation.json` (or removing new `baselines.json` when none existed before) without touching pre-existing runs or masking the original exception.
- Added: 9 focused regression tests (12 test cases; 23 total) in `backend/tests/test_ml_split_wiring.py` covering `functools.partial` (plain and with `ratios`), `functools.wraps`, `Mock(wraps=prepare_split)`, non-A2 `partial`, post-serialization dataset mutation, binary/evaluation write-failure cleanup, failed retrain `baselines.json` restoration, failed first `split.json` empty run-dir removal + export health, `atomic_write_joblib` temp-unlink non-masking, pre-write calibrator validation, and cleanup `OSError` non-masking.

## 2026-12-10: Refresh implementation status and export findings
- Updated: README reflects all four core models and the implemented warning-acknowledgement flow.
- Fixed: `/export` includes findings from the shared quality service (T-034).
- Verified: backend API tests 42 passed; changed-file Ruff passed; frontend lint, 75 tests, and build passed.

## 2026-12-09: Chat assistant answers with the LangGraph agent (T-031)
- Added: LangGraph agent (`app/agent/graph.py`): the LLM picks allowlisted tools, Sieve validates
  and runs them through the tool registry with the user's own session, and the LLM explains the
  filtered results. Invalid calls are rejected and reported, never corrected.
- Added: Groq client (`app/agent/llm_client.py`) with user-safe errors for a wrong key, the
  free-tier rate limit, timeouts and no internet; the rest of the app keeps working.
- Added: numeric check (`app/agent/faithfulness.py`): an answer whose numbers do not match the
  tool results ends with a warning note.
- Changed: `POST /chat` now answers with the agent when an LLM is configured (one `message`
  event per answer until T-032 adds streaming).
- Fixed (review): email addresses and phone numbers typed into a question are removed before
  anything is sent to Groq, and the chat notice now says that questions are processed by Groq.
- Fixed (review): tool calls with missing or blank arguments are rejected instead of being run
  with `{}`; the number check no longer accepts "5000" for a source value of 50.

## 2026-12-09: Cloud LLM switched from Ollama Cloud to Groq (T-031 preparation)
- Changed: the chat LLM is Qwen (`qwen/qwen3.8-27b`) on Groq's free tier, because Ollama Cloud
  no longer has free usage and offered no Qwen model (team decision, docs/ARCHITECTURE.md D-9).
- Changed: settings `OLLAMA_BASE_URL`, `OLLAMA_API_KEY`, `OLLAMA_MODEL` renamed to `LLM_BASE_URL`,
  `LLM_API_KEY`, `LLM_MODEL`; update your `backend/.env` from `.env.example`.
- Removed: the `ollama` package from `requirements-agent.txt` (Groq is called with `httpx`).
- Updated: chat cloud notice, LLM-unavailable message, README, AGENTS.md, BRD and Architecture.

## 2026-12-09: Production wiring of A3 training to A2 T-016 split artifacts (T-019, T-020, T-024, T-046)
- Updated: `train_models_job` in `backend/app/ml/train.py` now uses A2's merged T-016 leakage-aware split (`app.data.split_prepared.prepare_split` and `prepare_run_split`) by default instead of `temporary_prepare_split`, persisting `<session>/runs/<run_id>/split.json` (schema v2 provenance) for every trained model run after sufficiency checks pass so A4 can recover exact validation rows via `load_validation_rows` (with zero orphan artifacts on failed gates, skipped models, or cross-partition duplicates).
- Added: durable additive per-run marker `split_artifact_ref: str | None = None` (`"runs/<run_id>/split.json"` for A2-trained runs, `None` for legacy runs) on both `RunMetadata` (`backend/app/ml/contracts.py`) and `ExperimentRecord` (`backend/app/schemas/experiment.py`, no OpenAPI change) with producer-side consistency and on-disk existence enforcement in `save_run_artifacts` (`backend/app/ml/storage.py`).
- Added: raw-byte dataset fingerprint consistency verification in `_persist_and_verify_a2_splits` (`backend/app/ml/train.py`), checking raw CSV SHA-256 before persistence and reloading each persisted `split.json` via `load_split_artifact` to verify `artifact.dataset == experiment_record.dataset` (catching blank-line modifications and TOCTOU races, cleaning up newly written `split.json` files before rejecting).
- Updated: `backend/app/ml/contracts.py` aligns UTC mixed-timezone parsing and blank-group validation in `temporary_partition_validation_split` with A2 and marks remaining `# TEMPORARY` adapters explicitly (`temporary_build_preprocessor` pending A2 T-015, `temporary_partition_validation_split` pending A2 D2 50/50 validation partition, and `temporary_prepare_split` retired from `train.py` and kept only for A4's `loader.py` / `model_fixture.py` legacy compatibility).
- Added: `backend/tests/test_ml_split_wiring.py` (11 tests) covering shared A2 split reuse across all 4 core models, stratified/group/chronological v2 split persistence, `split_artifact_ref` strict-JSON & legacy compatibility + `save_run_artifacts` guards, blank-line CSV modifications (fit-time & TOCTOU), infeasible inner-partition safe rejection, mixed-timezone UTC ordering, zero orphan artifacts on failures/skips/duplicates, and end-to-end A3->A2 `load_validation_rows`->A4 scoring & grouped SHAP verification.
- Updated: Islam's `TASKS.md` rows (`T-019`, `T-020`, `T-024`, `T-046` kept `IN_PROGRESS` pending A2 T-015/D2; `T-021` stays `NEEDS_REVIEW`; `T-022`/`T-023`/`T-047` `COMPLETED`).

## 2026-12-08: TabPFN v2 core model integration and PR-5 task closeout (T-024, D9)
- Added: TabPFN v2 (`ModelVersion.V2`, `Prior-Labs/TabPFN-v2-clf`, 27.7 MiB, Prior Labs License v1.1 = Apache 2.0 + `"Built with PriorLabs-TabPFN"` attribution) as a core model alongside Logistic Regression, Random Forest, and XGBoost (`backend/app/ml/tabpfn_support.py`, `train_tabpfn_run` in `backend/app/ml/train.py`), sharing the same split, seed, temporary unscaled preprocessing pipeline, sufficiency gate, shared calibration, comparison, and `schema_version = 1` run artifacts (`classes_ == [0, 1]`).
- Added: graceful skip handling whenever TabPFN is uninstalled, local v2 weights are absent (CI stays weights-free), data exceeds real v2 limits (`1,000` CPU rows never overridden, `10,000` GPU rows, `500` raw/encoded features, `10` classes), or memory/runtime fails, recording clear reasons in `ExperimentRecord.skipped_models`, `evaluation.json`, and the Models page while other models still train; `ExperimentRecord` adds optional `model_license`, `model_limits`, and `skipped_models` fields and records honest `ClassImbalanceRecord(strategy="none_unsupported")`.
- Updated: `TrainRequest` defaults and `ModelsPage.jsx` check all four core models by default and display the required `"Built with PriorLabs-TabPFN"` attribution and license link; `backend/requirements.txt` adds `tabpfn==10.3.0`; `.github/workflows/ci.yml` pre-installs CPU-only PyTorch on `ubuntu-latest`; `scripts/setup.py` removes `--with-tabpfn` and pre-installs CPU-only PyTorch on Linux without NVIDIA GPU.
- Documented: TabPFN v2 license facts, limits, and CPU latency/memory measurements in `docs/PROJECT_CONTEXT.md` ("Spike notes"); updated `TASKS.md` (`T-047 -> COMPLETED`, `T-046 -> IN_PROGRESS` pending A2 T-015, `T-024 -> NEEDS_REVIEW`).
- Added: `THIRD_PARTY_NOTICES.md` with verbatim Prior Labs License v1.1 copy and `"Built with PriorLabs-TabPFN"` attribution in `README.md`; documented CPU-limit vs. default sufficiency-gate feasibility envelope (verified with an 800-row / 30%-positive default-gate end-to-end run), offline/empty-cache subprocess `predict_proba` reload test (`tests/test_ml_tabpfn.py`) + GPU-to-CPU portability limitation, and temporary unscaled one-hot preprocessing note (to revisit with A2 after `T-015`).

## 2026-12-08: Accepting data-quality warnings (T-014)
- Updated: training is refused while the dataset has blockers (422 `QUALITY_BLOCKED`) or warnings
  the user has not accepted (422 `WARNINGS_NOT_ACKNOWLEDGED`). Blockers can never be accepted.
- Added: the "I understand" ticks on the Data quality page are saved, and reset when the outcome or
  the prediction moment changes.
- Updated: each training run and the export record only the warnings accepted for that training.
- Fixed: the dashboard's data-quality card counts only warnings that are not accepted yet.
- Fixed: the dashboard's Models card says "Not trained yet" instead of showing an error.

## 2026-12-08: Random Forest model, split sufficiency gate, and class-imbalance handling (T-046, T-047)
- Added: deterministic `RandomForestClassifier` (`random_forest`, unscaled numeric pipeline via temporary `contracts.py` adapter, centralized conservative defaults in `backend/app/ml/train.py`, `schema_version = 1`, positive class last) wired into `ModelName`, `train_models_job`, `compare_models`, shared calibration, `docs/openapi.json` (additive enum value), and the Models page checkboxes (unchecked by default).
- Added: pure per-split training-data sufficiency gate (`backend/app/ml/sufficiency.py`) reading `[ASSUMPTION]` thresholds (`min_split_class_count = 20`, `min_split_groups = 5`, `min_calibration_rows_warning = 1000`) from `backend/app/config/thresholds.json`, enforced in all runtime training paths (`POST /train`, `train_models` tool, job manager) with `ValidationFailed` naming failing parts and missing counts and a non-blocking `< 1000` calibration-row warning in `ExperimentRecord.warnings`.
- Fixed: closed the outer-split vs inner-partition 2-per-class validation gap in `backend/app/ml/contracts.py` across stratified, group, and chronological splits, using an old-first group-split path that preserves exact `origin/main` row membership and ordering for every previously valid run and verifies inner 50/50 group partitionability (>= 2 groups per class in validation and passing `_partition_validation_group`) before accepting fallback splits.
- Added: train-only class-imbalance weighting (`class_weight="balanced"` for Logistic Regression and Random Forest; `scale_pos_weight` for XGBoost; no SMOTE/resampling) recorded in `ExperimentRecord.class_imbalance` and `hyperparameters`.
- Verified: backend `pytest` 654 passed, 1 skipped; `ruff check . ../scripts` and changed-file `ruff format --check` clean; `scripts/export_openapi.py` 14 paths; frontend `npm run lint`, 71 Vitest tests, and `npm run build` passed.

## 2026-12-06: Include quality findings in export (T-034)
- Fixed: `/export` now includes findings from the same quality, leakage, and personal-data service
  used by `/quality`; removed the obsolete limitation that these findings may be unavailable.
- Verified: API tests 42 passed; changed-file Ruff passed.

## 2026-12-06: Sync project status and workspace header
- Updated: README and project context now distinguish implemented workflows from pending integration.
- Updated: removed the redundant monogram beside the Sieve logo in the workspace header.
- Verified: backend 478 passed, 1 xfailed; frontend lint passed, 59 tests passed, and production
  build passed with the existing Plotly chunk-size warning.

## 2026-12-07: Saved setup is shown again (T-011, T-012)
- Added: `config` in the session response (`GET` and `POST /sessions`): the saved setup, or null
  (additive contract change).
- Fixed: the Setup page starts from the saved setup instead of an empty form, so saving again no
  longer overwrites it by accident.
- Updated: the Data quality page shows which setup the checks used, and confirms a re-check.
- Updated: the Data quality page counts blockers, warnings and info notes separately, matching the
  dashboard's warning count.
- Updated: plain tick boxes on the Setup page.
- Fixed: columns left out of the model no longer get quality findings, except repeated IDs (the same
  lead may be in the data twice).

## 2026-12-07: LLM input builder (T-030)
- Added: `build_llm_input()` in `app/agent/llm_input.py`, the only place that builds what is sent
  to the cloud LLM. Per-tool field allowlist (unknown tools withheld, raw sample rows, chart JSON,
  per-lead values and factors never sent), small-group count suppression, and cleaned,
  length-capped dataset text inside a delimited data block that the system prompt marks as data.
- Removed: the T-030 xfail marker in `tests/test_stub_contracts.py`.

## 2026-12-05: Shared calibration module and selection-set evaluation (T-022)
- Added: shared `backend/app/ml/calibration.py` module (`ProbabilityCalibrator`, `fit_and_select_calibrator`,
  deterministic fixed-bin calibration curves, and backend Plotly figure generation) evaluating
  `uncalibrated`, `platt`, and (at/above `calibration_isotonic_min_rows = 1000` in `thresholds.json`)
  `isotonic` on the calibration split and selecting the lowest selection-set Brier score, saving
  `calibrator.joblib` only when calibrated and falling back to `score_type = "relative"` with a
  limitation note otherwise.
- Updated: temporary split adapter in `backend/app/ml/contracts.py` honors `group_column`
  (disjoint groups, rejecting `< 2` validation groups), `time_column` (strictly earlier
  calibration vs later selection), or stratified random with fixed seed for both the 60/20/20
  split and 50/50 calibration/selection partition, and rejects `group_column` + `time_column`
  together with the standard error format; model selection and baselines run strictly on the
  selection split (`validation_selection`); test set remains touched once with the winning
  model's calibrator applied; `Metrics` includes `log_loss`; `ExperimentRecord`, `ModelResult`,
  and `docs/openapi.json` include additive `CalibrationReport` fields.
- Updated: Models page displays selection-split log loss, calibration curve rendered from backend Plotly
  JSON, per-candidate Brier/log-loss table, model switcher, and a plain-language Calibration vs.
  confidence explanation.
- Fixed (2026-12-07): hardened `backend/app/ml/{calibration,evaluate,train,storage}.py` with pre-cast binary label validation, `SCORE_TOLERANCE = 1e-9` score range/finiteness checks across calibrated and uncalibrated paths, `run_id` binding on `ProbabilityCalibrator` (`schema_version = 1`), and verified `load_calibrator` path/metadata checks.
- Verified: backend `pytest` 404 passed, 2 xfailed; Ruff clean; `export_openapi.py` 14 paths; frontend
  lint, 56 Vitest tests, and production build passed.
## 2026-12-06: Capstone report draft (T-043)
- Added: final report draft in `report/` (cover page, Introduction, Project Execution).
- Updated: README, BRD, ARCHITECTURE, PROJECT_CONTEXT and TASKS to match the current state
  described in the report. No code, requirement or API change.

## 2026-12-06: Measured, recall-first leakage and personal-data detection (T-013)
- Added: `docs/detection_evaluation.md`, generated by `scripts/evaluate_detection.py`: recall,
  precision, F2 and 95% ranges in plain sentences, on seeded columns, a frozen held-out leakage
  set and UCI Bank Marketing (AC-005 now passes on the real file).
- Added: leakage risk levels (`Finding.risk`): high and medium are WARNINGs, low is INFO listed
  for review. New rules catch fields filled in only after a win, update times, scores built from
  later data and follow-up counts; no rule removes a flag. Held-out recall 44% → 100% before
  contact.
- Added: Setup asks the user to confirm or correct the personal-data columns
  (`personal_data_columns`); those columns are never model inputs. Emails are now flagged from
  5% of values, and owner or sales-rep columns as names.
- Added thresholds: `leakage_unusual_auc`, `leakage_fill_pattern_auc`,
  `leakage_fill_pattern_high_auc`, `pii_email_match_fraction`, `pii_email_min_count`.

## 2026-12-03: Leakage-aware split service and artifacts (T-016, integration pending)
- Added: seeded stratified, explicitly selected group, and chronological splits; internal
  60/20/20 defaults, timestamp ties kept together, invalid inputs and group+time rejected.
- Added: split artifacts alongside model runs (`runs/<run_id>/split.json`) with dataset
  fingerprint, original row positions, partition sizes/class counts, and validation-row recovery.
- Added: an A2 builder compatible with the existing A3 `PreparedSplit`; production A1/A3
  wiring is pending. No session configuration, model schemas, or API contracts changed.
- Added: `prepare_run_split` returns `PreparedSplit` and the persisted split reference using
  A3's supplied run ID, without recalculating partitions for artifact persistence.
- Updated: internal split artifacts use schema v2 with both the original CSV fingerprint and
  a source-dataframe fingerprint captured at split creation. V1 metadata remains readable,
  but validation-row recovery requires v2 provenance. A4 production recovery wiring is pending.

## 2026-12-03: Model comparison endpoint and Models page (T-023)
- Added: `GET /sessions/{session_id}/models` (`compare_models` tool) assembling `ModelComparison`
  from local session artifacts with required `random_ranking` and `prior_rate` baselines,
  training/inference timings, calibration labels, honest baseline-comparison limitations,
  404 `NO_TRAINED_MODELS` before training, and 409 `SESSION_CORRUPTED` validation.
- Updated: Models page with model selection, background training job polling and error recovery,
  validation comparison table with baselines, and single-touch holdout test panel for the
  validation-selected model only, plus Vitest coverage.
- Verified: backend `pytest` 371 passed, 2 xfailed; Ruff clean; OpenAPI unchanged (14 paths);
  frontend lint, 54 Vitest tests, and production build passed.

## 2026-12-02: Upload and session fixes (T-006, T-008) and split columns (T-011)
- Added: optional `group_column` and `time_column` in the session config, for A2's split
  (additive contract change, PR #10).
- Fixed: uploads with fewer than two columns are rejected (`TOO_FEW_COLUMNS`); a damaged stored
  dataset returns 409 `SESSION_CORRUPTED` instead of an upload error.
- Updated: the Upload page asks before deleting a session, and forgets an expired or deleted
  session with a message instead of showing an error.
- Verified (after syncing with `main` on 2026-12-05): backend 398 passed, 2 xfailed; frontend
  59 passed; lint, ruff check, and build passed.

## 2026-11-29: Clarify current implementation status
- Updated: README now distinguishes working backend capabilities from mock-only demonstrations and
  lists the major workflow features that are still incomplete on `main`.
- Verified: documentation-only change; no tests run.

## 2026-11-29: Workspace shell refinement
- Updated: app navigation now uses a compact numbered workflow rail on smaller screens and
  automatically brings the active step into view; wide screens retain the vertical workflow rail.
- Updated: workspace identity, upload heading, file picker, and shared surfaces now use a more
  consistent visual hierarchy. Added reduced-motion support.
- Verified: frontend lint passed, 31 tests passed, and the production build passed with the existing
  Plotly large-chunk warning.
## 2026-11-29: Evaluation protocol and XGBoost training (T-021, T-020)
- Added: validation-only model selection (`select_best_model`), single-touch holdout test
  evaluation (`SingleTouchTestEvaluator`), Precision@K validation and split-size clamp warnings,
  and `<session>/runs/evaluation.json` persistence (`T-021`).
- Added: deterministic `XGBClassifier` training (`T-020`) sharing the same split and seed as
  Logistic Regression with per-model unscaled numeric preprocessing, plus test-split baseline
  metrics and `selection_basis` / `selected_for_test` / `test_evaluation_count` fields on
  `ExperimentRecord`.
## Unreleased — Local A4 scoring and explanations (T-025 through T-028)

- Added session-local staging for unlabeled scoring CSVs. Scoring refuses saved models that use
  a column now marked as personal data.
- Updated the Score page to show the selected run, source data row numbers, relative scores or
  calibrated probabilities, base-model SHAP factors, and scoring findings. Replaced uploads and
  changed sessions clear prior results. The multipart Score endpoint now uses the UI-only scoring
  tool and returns the existing result contract (T-027, T-028).
- Scoring and explanations resolve published v1 winners under either `validation` or
  `validation_selection` when the selected experiment record matches the published basis.
  Sessions without an evaluation file can use a single saved run implicitly.
- Restored deterministic outer split replay for eligible legacy stratified Logistic Regression
  runs used by historical explanations and optional scoring factors.
- Local scoring supports LR, XGBoost and Random Forest v1.0 relative runs and saved Platt or
  isotonic calibration. Calibrated runs require a valid run-bound calibrator, and exact ties in
  emitted scores use input order, including ties introduced by isotonic calibration.
- Optional factors use grouped SHAP for the final top-ranked leads. LR and XGBoost explain
  base-model log-odds, and Random Forest explains base class-1 probability. Tree factors use
  fitted tree paths without historical rows. LR factors prefer verified saved validation rows,
  with eligible stratified replay only when the artifact is absent. `factor_rows=0` skips attribution.
- Connected the Explain page to UI-only global and local SHAP endpoints. Historical tree
  explanations require a verified v2 split artifact. Eligible LR runs can use stratified
  replay when the artifact is absent. Calibrated outputs are displayed separately from SHAP.
- Added local Logistic Regression v1.0 artifact validation for the saved model, fitted
  pipeline, metadata, and experiment record. Checks cover transformed feature order and
  groups, target and positive-label consistency, and the dataset fingerprint and temporary
  split during reconstruction.
- Added new-lead schema and numeric validation, controlled transformation and prediction
  failures, and binary probability checks. Relative scores rank in descending raw-score
  order, with exact ties broken by input position and duplicate leads retained.
- Added global and local grouped SHAP explanations with causal disclaimers, SHAP output
  validation, and an optional-factor fallback that keeps rankings available and logs a
  fixed message.
- Verified 121 A4 and A3 regression cases, including public SHAP base-value consistency
  and grouped additivity against the model margin.
- Verified the full backend suite after synchronization with `main`: 348 passed,
  2 xfailed (T-016 and T-030), and one existing deprecation warning. Backend and
  scripts Ruff checks passed.

## 2026-11-30: Leakage and personal-data detection (T-013)
- Added: the quality report flags suspected leakage (a column that predicts the outcome almost
  perfectly, post-outcome names such as stage or won/lost, contact activity when predicting
  before contact) and likely personal data (names, emails, phones, addresses, notes).
- Added: thresholds `leakage_single_feature_auc` (0.95) and `pii_value_match_fraction` (0.3).
- Updated: the Setup page leaves personal-data columns unticked by default.
- Verified: backend 246 passed, 2 xfailed; frontend 46 passed; lint, ruff, and build passed.

## 2026-11-30: Setup and data-quality report (T-011, T-012, merged in PR #8)
- Added: `GET /sessions/{id}/quality` returns real findings (too few rows, one-outcome or
  non-binary target, outcome column not found, small or rare outcome class,
  missing/empty/constant columns, duplicate rows and IDs, placeholder values, numbers/dates
  stored as text, infinite values, similar labels, high cardinality, unreadable bytes, skipped
  lines). `can_continue` is false if any BLOCKER exists.
- Updated: Setup page picks the outcome column from the dataset and lets the user set the
  converted value and confirm features; Quality page shows each finding's column and counts.
- Verified: backend 193 passed, 4 xfailed; frontend 43 passed; lint, ruff, and build passed.

## 2026-11-29: Workflow page design polish
- Updated: Setup, Data quality, Explore, Models, Explain, Rank new leads, and Export pages now
  have guided page headers and tailored glass panels, summaries, forms, and report layouts.
- Updated: workflow layouts adapt to smaller screens while preserving existing API states and actions.
- Verified: frontend lint passed, 30 tests passed, and the production build passed with the existing
  Plotly large-chunk warning.

## 2026-11-29: Export/report (T-034)
- Added: `/export` now assembles a local report from session inspection, acknowledged overrides,
  experiment records, and persisted baselines without raw dataset rows or PII columns.
- Added: export-page Vitest coverage for loaded and unloaded sessions.
- Verified: all 26 API tests passed, 30 frontend tests passed, Ruff/lint passed, and the frontend build passed.

## 2026-11-29: Sieve logo and app-wide glass styling (T-033)
- Added: supplied Sieve logo in the application header and workflow shell.
- Updated: Upload, Setup, Quality, Explore, Models, Explain, Score, and Export pages share
  consistent glass panels, frosted forms, tables, findings, and loading/error surfaces.
- Verified: 30 frontend tests passed, ESLint/Prettier passed, and the production build passed.

## 2026-11-29: Glass dashboard redesign (T-033)
- Updated: dashboard to a modern indigo-teal glassmorphism design with a gradient hero,
  translucent bento cards, frosted navigation, and responsive workflow tiles.
- Verified: 30 frontend tests passed, ESLint/Prettier passed, and the production build passed.

## 2026-11-29: Dashboard card redesign (T-033)
- Updated: dashboard now uses a modern responsive card layout for quality, models, features,
  ranking, system status, and workflow navigation.
- Verified: 30 frontend tests passed, ESLint/Prettier passed, and the production build passed.

## 2026-11-29: Dashboard assembly (T-033)
- Added: dashboard summaries for backend health, data quality, warnings, selected model, primary metric,
  top feature names, and the new-lead ranking workflow.
- Added: dashboard Vitest coverage for loaded and unloaded sessions.
- Verified: 28 frontend tests passed, ESLint/Prettier passed, and the production build passed.

## 2026-11-29: Session expiry cleanup (T-035)
- Added: startup cleanup deletes expired session folders while preserving corrupted sessions.
- Added: the frontend validates a stored session ID and clears expired or deleted sessions.
- Verified: targeted backend expiry tests, Ruff, frontend lint, and 26 Vitest tests.

## 2026-11-29: GitHub repository configuration
- Added: CI concurrency cancellation and 20-minute job timeouts.
- Updated: CODEOWNERS with the repository owner as fallback; area-specific assignments remain pending.
- Documented: required `main` branch protection and status checks.

## 2026-11-29: M0 dependency pinning and full verification (T-010)
- Added: exact dependency pins in `backend/requirements.txt` and `backend/requirements-dev.txt`,
  `frontend/package-lock.json`, and `npm ci` with caching in `.github/workflows/ci.yml`.
- Fixed: added `"endOfLine": "auto"` to `frontend/.prettierrc.json` so Prettier passes on both
  Windows CRLF and Linux LF checkouts.
- Verified: backend tests (`110 passed, 6 xfailed`), Ruff, OpenAPI export (14 paths), and frontend
  lint, unit tests (`26 passed`), and production build.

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
