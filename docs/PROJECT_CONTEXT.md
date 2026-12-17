# PROJECT_CONTEXT.md: current state and handoff

## Current status

2026-12-16 final A2 handoff: PR #41 now includes inactive injected-client preparation
and exact-reference analysis UI, synthetic offline workflow/HTML export and an explicit
A5 cloud acceptance gate. PR #40 provides provisional read-only Full snapshot handoff;
no production lifecycle/policy is activated. Fresh evidence: native backend 1799/16,
frontend 126; conditional combined backend 2226/21. Manual A5 gate: 3 failed/1 passed,
a release blocker for A5 adoption, not part of passing unit counts. T-017/T-018 remain
IN_PROGRESS. See A2_SUBMISSION_READINESS.md for exact boundaries and owner decisions.

### Independent A2 snapshot handoff (2026-12-16; PR #40)

2026-12-16 independent A2 completion: PR #40 now also provides reusable Full content,
shared canonical identity binding and a provisional read-only snapshot verifier with
recover/prepared/split_result methods. It authenticates no active lifecycle and creates
no files. Exact source/membership/identity checks and all saved/public contracts remain.
See A2_PROVISIONAL_INTERFACES.md. PR #41 owns inactive UI ports/demo/cloud acceptance.
T-017/T-018 remain IN_PROGRESS until owner approvals and actual production adoption.

### Previous materialization handoff (2026-12-16; preserved)

2026-12-16 A2 materialization follow-up: isolated branch
`a2/prepared-split-materialization` starts from main `ef07fa8`, including merged PRs #38
and #39. The existing preparation path now shares `_prepared_from_membership` with
future A2 restoration callers. This helper is non-authoritative: it takes an already
validated stable source/membership snapshot, performs construction-compatibility checks
and produces the existing PreparedSplit without splitting or storage/lifecycle actions.
Current post-training EDA/API behavior is unchanged; no pre-training lock is adopted.
All prior integration work, branches, backups and both stashes remain preserved.
T-017 remains IN_PROGRESS. Earlier publication notes below are historical snapshots.

### Previous submission-audit status (2026-12-16; preserved)

2026-12-16 submission audit on current main `ef07fa8`: A2 preprocessing/Full splitting,
identity and saved-run recovery are merged (PR #25/#26/#38/#39); actual A3 training adopts
them. T-015/T-016 acceptance is verified; T-017/T-018 retain the production blockers in
[A2_SUBMISSION_READINESS.md](A2_SUBMISSION_READINESS.md). New A2-only page hardening and
real API workflow tests are isolated on `codex/a2-submission-readiness`, not the preserved
multi-owner prototype. PR #40 is green, conflict-free and Ready for Review; Islam requested.
No PR was approved/merged. No production disclosure or pre-training lifecycle was assumed.

### Previous current-status snapshot (2026-12-15; preserved)
Local `origin/main` at `7cc472f` contains the merged core A4 implementation (PR #37). Local
`kareem.dev` at `a216234` adds the reviewed TabPFN Explain UX and the App test-harness fix.
The team accepted training, evaluation, scoring and ranking for Logistic Regression, Random
Forest, XGBoost and TabPFN v2. The first three support Global and Local SHAP and Score factors
where available. TabPFN explicitly reports SHAP and factor unavailability. A2 saved Train recovery
and identity utilities are present through PRs #38 and #39. Later A2 and A6 integration remains
separate. Task status lives in TASKS.md.

## Last session — H8-C A4 documentation closure (2026-12-16)

- Updated the two team-approved BRD requirements, the four A4 task rows and the changelog.
  T-025 through T-028 are implementation-complete for the accepted scope and marked `NEEDS_REVIEW`
  for independent closure review. The evidence distinguishes PR #37's merge from `a216234` and
  from later team integration.
- H7-B.5 recorded 2,015 backend passes and 21 skips on `7327154` with integrated main `ef07fa8`.
  H8-B.1 recorded 113 frontend passes and zero failures with the exact lockfile, along with ESLint,
  Prettier and a production build. These frontend checks used the exact candidate later committed
  as `a216234`. The prior H8-B Chrome smoke passed TabPFN Explain unavailability, the neutral
  state and Models link, TabPFN ranking with an informational factor notice, and LR Global and
  Local SHAP. It reused the fitted H6 artifact without retraining or changing model selection.
- The team closed the TabPFN SHAP, KV-cache and native feature ablation research for this release.
  Production uses `fit_preprocessors`. The historical encoded-pipeline and native ablation
  experiments remain in external evidence, summarized in `A4_Final_Research_and_Delivery_Summary.md`
  under `C:/Users/ASUS/Desktop/Sieve/A4_Evidence`.
- Native Full TabPFN relative scoring and fitted offline reload are verified. The native lifecycle
  with a naturally selected saved calibrator remains unverified. Ordinary Windows job-status
  polling previously stranded a job in `RUNNING`. H7-B.5 used delayed polling for its successful
  workflow, and H8-B started with saved sessions. Local verification was Windows-focused.
  Optional live-agent and LangGraph coverage remains limited. All leads retain their source
  positions and exact final-score ties follow upload order. Duplicate equality normalization
  applies only to byte-identical dense transformed rows within one scoring operation.
- Later A2 PRs #40 and #41 and A6's pending cohort/job PR require their own integration checks.
  Compare the H6 fixture fingerprints after A2 integration and retest ordinary job polling after
  any A6 fix. Review CI on the actual integration candidate. README's delivery status and the three
  A4 route entries in ARCHITECTURE need owner coordination. The H8-A audit also records adjacent
  Dashboard and comparison/export limitation messaging for their owners.
H7-B.2 merged main `ef07fa8` into `kareem.dev` at `52c4b1e`. The baseline
already includes A3 PR #34, PR #35's saved-cohort EDA and A5 chat streaming (PR #36).
A2's verified Train recovery and identity utilities are present through PRs #38 and #39.
Kefah's local changes add the pre-training manifest lifecycle: EDA and production training
share the locked Full split, with training-time fingerprint/revision checks. The demo cell
minimum is configured at 5; charts/cell aggregates for real or unverified uploads remain
suppressed pending privacy approval and a trusted synthetic-demo source.
A4 ranks leads with all four core models and supports historical LR, Random Forest and
XGBoost explanations. Mock mode displays sample fixtures. Task status lives in TASKS.md.

## Last session - Cohort lifecycle and T-048 (2026-12-16)

- Added `POST /sessions/{id}/cohort/lock` and a persisted `CohortManifest` with immutable
  revisions and atomic activation through `session.json`. `GET /sessions/{id}` exposes the
  current manifest state (`LOCKED`, `TRAINING`, `TRAINED`, or `FAILED`); config changes
  invalidate the active lock, and restart recovery makes interrupted locks retryable.
- EDA reads the saved Full split before training through the existing `load_full_cohort`
  adapter and `EDAAnalysisIdentity`; no Azzahraa EDA core/identity code was replaced.
  Real/unverified charts and cell aggregates remain suppressed.
- Training reloads and validates the locked config, dataset bytes/frame, seed, split digest,
  and membership before fitting. Per-run split artifacts still carry those exact memberships
  and the existing `split_artifact_ref` contract consumed by A4.
- Defaults confirmed: seed 42 (not the only accepted seed); train/valid/test 0.6/0.2/0.2,
  with Full validation split equally into calibration/selection; split minimums 20 per class
  and 5 groups; isotonic and calibration-warning row thresholds 1000. Version tags are
  `cohort-lock-v1`/schema 1, existing `t016-v1`, `conversion-label-v1`,
  `split-sufficiency-v1`, and `eda-core-v1`.
- Configured synthetic-demo cell minimum is 5 (`eda_demo_min_cell_count`); the API has no
  user-controlled synthetic marker, so the policy is not activated for uploaded data.
- Completed T-048: background training and direct EDA, cohort locking, Score, and SHAP share
  the process-wide heavy-operation guard. The guard regression verifies EDA cannot overlap a
  queued heavy job.
- Verification: `backend\.venv\Scripts\python.exe -m pytest backend\tests\test_cohort_manifest.py
  backend\tests\test_jobs.py backend\tests\test_api.py backend\tests\test_openapi_contract.py
  backend\tests\test_config.py backend\tests\test_split.py backend\tests\test_split_full.py
  backend\tests\test_split_train_recovery.py backend\tests\test_eda_saved_train.py
  backend\tests\test_ml_split_wiring.py backend\tests\test_a4_consumer_foundation.py -q
  --basetemp=backend\test-temp\cohort-final-verification-3 -p no:cacheprovider` -> 376 passed,
  1 existing Starlette/httpx deprecation warning, including checks that publication failures
  do not activate partial locks and that EDA rejects a changed saved split. Ruff check,
  formatting, and `git diff --check` passed. OpenAPI regeneration wrote 15 paths; parity passed
  in the test run.
- Fixed the PR CI compatibility failures found after the first push: EDA now reports the
  selected model run ID after training, `cohort_*` split-only folders are excluded from model
  run listings, export preserves recorded acknowledgement overrides, and insufficient splits
  remain failed jobs rather than synchronous 422 responses. Final broad backend verification:
  443 passed, 1 skipped, 1 existing Starlette/httpx deprecation warning.
- Review follow-up queues training before heavy-lock acquisition; the worker creates/reuses the
  locked cohort and transitions its manifest, while duplicate job reservations are atomic.
  Train requests that omit seed inherit the active cohort seed; queued work rejects a changed
  config snapshot rather than silently training a different setup.
- Review follow-up (2026-12-17) binds each queued Train job to `cohort_revision` and
  `expected_cohort_revision` at creation time, rejects explicit Train seeds that conflict
  with the locked cohort, and validates revision/seed in the deferred worker before setting
  `TRAINING` or locking a cohort so stale/conflicting jobs cannot modify the active cohort.
- PR #42 review fixes (2026-12-17): excluded `cohort_*` folders from
  `backend/app/scoring/loader.py:_legacy_run_id` so Explain/Score/Dashboard return 422
  `VALIDATION_ERROR` before training; added regression test in `test_cohort_manifest.py`;
  closed `_train_models` config-change TOCTOU window, removed dead `split_ref` fallback in
  `eda.py` and unused `cohort_error` read in `train.py`, and renumbered `D-10` in
  `docs/ARCHITECTURE.md`.
- Verification: `test_cohort_manifest.py`, `test_a4_score_api.py`,
  `test_a4_scoring_and_explain.py`, `test_jobs.py`, and `test_api.py` -> 332 passed,
  1 skipped (TabPFN v2 weights absent), 1 existing Starlette httpx deprecation warning;
  `ruff check backend`, `ruff format --check`, and `git diff --check` passed.
- **Next:** teammate review and approval of PR #42; keep real-data chart release disabled
  until privacy approval and a trusted synthetic-demo source.

## H7-B.5 A4 release verification (2026-12-16)

- Local release classification is **READY FOR PUSH WITH EXPLICITLY DISCLOSED LIMITATIONS** at `7327154`,
  based on integrated main `ef07fa8`.
  H7-B.5 changed only verification documentation.
- Backend with the pinned WBS dependency and an empty checkpoint cache passed 2,015 tests and skipped
  21, with zero failures or collection errors. The run used Windows/Python 3.13.3. Ruff lint, OpenAPI parity, and H7-B.3/B.4 formatting passed.
  The broader formatter identifies five pre-existing files. Frontend lockfile Vitest
  4.1.12 passed 104 tests, and ESLint, Prettier and the build passed.
- Genuine CPU TabPFN passed seven tests for native inputs, fitted reload, and saved
  calibrator use. The bounded native Full run selected relative scoring with an exact
  fresh-process raw and final score match. TabPFN SHAP and KV-cache research remain open.
- Ordinary Chrome polling reproduced A6's Windows job-store sharing violation and stranded
  the job in RUNNING. A 12-second first-poll delay verified the workflow through Explain,
  two Score uploads, Dashboard, and Export. The ordinary polling limitation remains open.
- Exact final-score ties retain source order. The additional equality guarantee applies to
  byte-identical dense transformed rows within one upload.
  Broader representation equality and material duplicate disagreement require reviewer
  agreement. GitHub CI and peer review remain pending. Local evidence is in the external
  H7-B.5 reports.

## H7-B.4 A4 review fixes and duplicate equality scope (2026-12-16)

- Historical Explain exercises A3's real selected calibrator and separate saved isotonic
  Full runs for XGBoost and Random Forest. The test-only fixture fits isotonic on the
  calibration partition, evaluates it on selection rows, and publishes through A3.
- Score rejects duplicate direct DataFrame columns and keeps the primary upload exception
  when temporary-file cleanup fails. Explain renders unavailable base-model output and
  retains numeric zero and separate calibrated probabilities.
- The focused backend, OpenAPI and Explain page checks passed locally. The same real
  XGBoost Explain case passed with both isotonic and Platt. Installed Vitest 3.2.7
  differs from lockfile 4.1.12. Full-suite verification, CI and peer approval remain pending.
- NFR-010 covers setup, run and test portability. The published A4 ranking behavior
  preserves all source positions and uses input order for exact final-score ties.
  H7-B.3 guarantees byte-identical dense transformed rows equal scores within one
  operation. Sparse and native DataFrame equality would require an explicit contract.

## H7-B.3 numerical correctness and test isolation (2026-12-16)

- Score uses the first input position's validated outputs for byte-identical dense numeric rows
  at the raw and calibrated stages. Prediction and calibration keep the original batch order
  and shape. Every upload row retains its position and exact ties rank by input order.
- The all-skipped selection test creates its own empty TabPFN cache in each case. Focused
  verification exercised both empty and genuine external cache settings without TabPFN fitting.
- Controlled tests reproduced adjacent-float drift before the fix and passed after it for
  relative scoring, Platt and isotonic. Focused public LR, RF and XGBoost workflows and
  historical SHAP checks passed. The real LR drift was absent on the tested Windows environment.
- The equality guarantee applies to byte-identical dense transformed rows within a scoring
  operation. Sparse and native DataFrame predictors keep their existing representation and
  per-row outputs. Full-suite and peer review remain pending.

## H7-B.2 merge handoff (2026-12-16)

- A4's validation snapshot uses A2's shared validated reader and retains exact outer
  validation order. The Full loader passes the verified artifact to storage checks
  and reuses the rows for Explain. Historical outer-only and eligible LR replay paths remain.
- Focused local checks passed 712 A2/split cases and 53 A4/storage cases. The Full LR
  probe verified one dataset read, one split read and reuse of all 240 outer validation rows.
  Ruff lint and format checks passed.
- The merge was committed as `52c4b1e`.

## Previous A4 session - release verification (H7-A, 2026-12-13)

This verification followed the A4 production integration at `ffb0593`, based on fetched
main `902292b`.

- The first A4 PR covers fitted T-015 preprocessing, validated Full provenance, loaded calibration,
  four-model scoring, and three-model SHAP. LR and XGBoost explain raw log-odds. Random Forest
  explains raw class-1 probability. Historical replay and current-feature privacy checks remain.
- The native TabPFN CPU lifecycle uses `fit_preprocessors`. H5-F verified exact offline reload
  parity for a relative-scoring run. H7-A passed seven real checkpoint tests, including legacy
  reload, saved calibrator use and native categorical/missing-value serialization. TabPFN SHAP
  and KV-cache work remain a separate follow-up.
- Full frontend verification passed 96 tests plus lint and build. Installed Vitest 3.2.7 differs
  from the pinned 4.1.12. The Plotly chunk warning remains. Live OpenAPI, Ruff and pip check passed.
- The continued full backend run finished with 1,445 passed, 21 skipped and one collection
  error. The local environment lacks pinned `openpyxl==3.1.5` for the WBS tests. The same collection
  error reproduced on archived main. The complete exact-pin verification remains a release gate.
- Real Chrome verified the calibrated LR upload-to-Explain-and-Score flow and relative TabPFN
  Score with explicit Explain unavailability. The successful run delayed its first job-status read.
  Ordinary polling reproduced a Windows job-record sharing violation, also reproduced on fetched
  main `902292b`. A6 owns the shared job coordination follow-up.

## Previous A4 session - production integration (H5-F, 2026-12-13)

- The A4 loader checks the paired run documents, fitted policy and descriptions, model/feature
  schema, saved calibration, and the published winner. See [A3 artifact contract](A3_ARTIFACT_CONTRACT.md).
- Both documents identify a declared Full run. Score and Explain reject missing or damaged required
  provenance. Historical SHAP uses one verified snapshot in exact outer validation order.
  Eligible markerless LR still replays only when the split is absent. Optional attribution failures
  still preserve valid ranks. Current PII safeguards, UI-only tools and T-048 remain in effect.
- Native TabPFN consumes `fit_preprocessors` artifacts. H6 must benchmark fitted-context cache modes
  on the final native pipeline and validate reproducible SHAP against exact small coalitions under
  explicit runtime and memory limits. See the external H5-F evidence before changing availability.
- The bounded native CPU run published and scored two identical uploads. A fresh offline process
  with an empty checkpoint cache matched pre-serialization scores exactly, with refitting and
  executor initialization blocked. This run selected relative scoring. TabPFN Explain and factors
  remain unavailable.
- Focused verification passed 17 tests on the merged-main archive and 361 integrated backend cases
  (five checkpoint-dependent tests skipped in the empty-cache suite), including live OpenAPI. Public
  cases covered LR stratified, XGBoost group and RF chronological splits, plus EDA invalidation.
  Frontend Models, Score, Explain and API passed 27 tests with installed Vitest 3.2.7 (lock 4.1.12).
  Ruff, pip check, frontend lint and build passed. Comprehensive verification remains H7.

## Prior main handoffs

### Identity canonicalization follow-up (2026-12-15; preserved)

2026-12-15 identity review follow-up: `a2/identity-canonicalization-fixes` is an
owner-authorized isolated branch from main `9571213`, which already includes merged
PR #38. It contains only the seven-file review-fix delta and accompanying handoff notes.
The verified patch is retained, with an additional pre-coercion native-string version
check and ten focused regression cases. All previous worktrees,
local changes, safety stashes and backup references are preserved. This is a separate
Draft follow-up targeting main; PR #38 stays merged and unchanged, and #29 stays closed.
T-017 remains IN_PROGRESS pending the documented production adoption.

### Reconciliation snapshot (2026-12-15; preserved)

2026-12-15 reconciliation: PR #38 (`a2/verified-recovery-identities`) incorporates main
`257c25b` (Nataly's merged chat-streaming PR #36). The only conflict was the changelog
header insertion; both complete dated entries are retained. All ten A2 Python source/test
files match reviewed head `0a4fcb3`; incoming production code, A3 contracts and OpenAPI
match main. PR #29 is closed as superseded; #38 is Ready for Review with Islam requested.
T-017 remains IN_PROGRESS pending the previously documented production adoption.

### Publication snapshot (2026-12-14; preserved)

A2 publication update (2026-12-14): the authorized isolated branch
`a2/verified-recovery-identities` starts from main `902292b`. Its Train recovery uses the
native Full reader and one validated source snapshot. Pure cohort/analysis identities and
a saved-Full adapter compose with the existing EDA core without a new lifecycle. The active EDA adapter,
HTTP 422 behavior and shared API schemas are preserved. Original worktrees/stashes and
Draft PR #29 remain untouched. The following team status is a preserved historical snapshot.

As of 2026-12-12 (`main` through PR #28), upload, saved setup,
quality/leakage/PII checks, warning acknowledgement (including dashboard follow-up PR #21),
four-model training and comparison (LR, RF, XGBoost, TabPFN v2) with A2 T-016 v2 split artifacts
and publish-phase rollback hardening (PR #23, PR #27), calibration reporting, dashboard, export
with shared quality findings (PR #24), and the Groq-backed LangGraph chat agent (T-031, PR #22)
are merged on `main`; PR #28 adds the data-driven project map and its refresh tooling. T-040's
generic Excel export of `TASKS.md` is complete on `kefah.dev`, with template-specific formatting
explicitly skipped; its focused tests passed.
Production training still uses temporary adapters in `backend/app/ml/contracts.py`
for preprocessing (`T-015`, open in PR #26) and the 50/50 calibration/selection validation partition
(`T-016 full_level`, open in PR #25) while A2 integration completes (KI-6); `temporary_prepare_split`
is retained only for Legacy LR Replay of older runs (removal to be coordinated with A4 later).
Explain page, Global/Local SHAP, and Score page (`T-025`/`T-027`) are implemented and tested on
`kareem.dev` (with `load_validation_rows` already integrated in `explain/history.py` for persisted
split artifacts) but not yet merged to `main`, which is the only reason `main` still returns 501
for those endpoints. EDA core is open in PR #29; EDA API/UI wiring and SSE chat streaming (`T-032`)
remain pending. On `kefah.dev`, T-048 adds a process-wide heavy-operation lock for registered jobs
and direct callers; training is guarded, while future SHAP/scoring integrations must use the same
context manager.
T-036/T-039/T-042 are blocked on the Score page (T-028), and T-042 also needs actual participants.
Shared report/slides/rehearsal tasks T-043–T-045 are blocked pending verified evidence and team inputs.
Mock-mode results are sample fixtures, not analysis of uploaded data. Task status lives in `TASKS.md`.

## Last session
- **Date / scope:** 2026-12-16; A2 independent submission completion on authorized PR #41
  branch. Original worktrees, stashes and backups preserved; no dependency changes.
- **Code:** optional inactive cohort preparation/client UI; exact-reference EDA rendering;
  synthetic real-tool workflow/export and offline A5 projection acceptance gate. No A3/A4/
  A5/A6 production implementation, shared public schemas or OpenAPI changed.
- **Verified:** pinned backend 1799 passed, 16 skipped; frontend 126 passed; Ruff,
  formatting, lint/build, whitespace and OpenAPI parity pass. Conditional actual #37/#40/
  #41 backend 2226 passed, 21 skipped; frontend 137 passed, lint/build passed.
  Existing Plotly chunk warning persists.
- **Release gate:** explicit `tests/acceptance/eda_cloud_contract.py`: 3 failed, 1 passed;
  missing/withheld state is ignored by A5 projection. No requests sent; no unit skips hide it.
- **Next:** independently review PRs #40/#41; approve A3/A6 lifecycle/disclosure contracts;
  A5 fixes gate and A4 resolves #37 review/conflicts. Then joint production acceptance.
  T-017/T-018 remain IN_PROGRESS. Exact instructions in A2_SUBMISSION_READINESS.md.

### Previous session (PR #40 snapshot handoff; preserved)
- **Scope:** 2026-12-16 A2 independent completion in existing PR #40 branch.
- **Done:** Extracted SplitArtifactContent, shared _bind_full_snapshot preserving PR #39,
  added FullSnapshotReference/verify_full_snapshot with exact recovery, PreparedSplit
  materialization and detached source-bound results for A3's existing saver.
- **Authority:** Read-time consistency only. No manifest, allocation, active reference,
  storage/API, operator policy, cloud transmission or training-orchestration adoption.
- **Tests:** Frozen full backend 2011 passed, 16 skipped, no failures; includes 121 new
  snapshot cases and all existing A2/A3/API/OpenAPI regressions. Earlier 1984 result
  predates the completed split_result handoff and is historical. Ruff/format verified.
- **Limits:** A6/A3 must authenticate current tokens, hold/recheck state locks and verify
  dataset/config/revision before run publication. Source scans/copies do not bound RSS.
- **Next:** Peer review this A2 interface; operator/lifecycle decisions remain with owners.

### Previous session (materialization verification; preserved)
- **Date / scope:** 2026-12-16, Azzahraa (A2), isolated membership materialization PR.
- **Done:** Extracted `_prepared_from_membership(df, result, *, features, positive_label)`
  returning `(PreparedSplit, original_result)`. Existing public signatures and constructor
  fields remain; saved positional order, target alignment, inner partitions and outer-only
  callers are preserved. Output feature/index containers are detached from caller inputs.
- **Boundary:** No file I/O, hashing, splitter, lifecycle, policy or provenance authority.
  The caller supplies a stable source verified by the existing splitter/reader. Full
  source/membership/leakage/sufficiency validation remains there; local guards reject
  incompatible construction inputs and conflicting saved positive-label semantics.
- **Tests:** Fresh final candidate on the existing Python 3.11 environment: full backend
  `pytest tests -q --tb=short -p no:cacheprovider` passed 1890 tests, 16 skipped, no failures
  or deselections (98 new restoration cases, 51 API/tool cases and two OpenAPI checks
  included). All 17 direct dependency pins match; no dependencies installed or changed.
  Ruff across backend/scripts, changed-file formatting, whitespace, `pip check` and
  generated OpenAPI parity passed. An independently exported main-ef07fa8 reference
  matched all PreparedSplit fields, returned results and public signatures in 20 cases:
  three strategies, both levels, three index layouts and supported scalar subclasses.
  This one-off comparison is not a historical-Git dependency of the committed tests.
  Compatibility probing caught overstrict scalar guards before publication; existing
  string/integer subclass behavior is retained and covered by two regression cases.
  Skips: 11 optional LangGraph, one absent UCI dataset, one Windows symlink permission
  and three uncached TabPFN weight tests. Four third-party warnings; real uncached
  TabPFN execution is not claimed. No full-source snapshot or validation is duplicated.
- **Publication:** The owner explicitly authorized this isolated feature-branch exception.
  General personal-branch rules, independent review, CI, merge commits and normal pushes
  remain in force. Draft peer review by Islam verifies A3 compatibility before adoption.
- **Next:** A3/A6 must separately agree/adopt the authoritative pre-training cohort
  lifecycle and validated-reader boundary. No A3 orchestration, A6 state/schema/API, A5
  cloud projection or frontend implementation is included. T-017 is not completed.

### Previous submission verification session (preserved)
- **Scope / date:** 2026-12-16, A2 final submission audit and focused completion candidate,
  `codex/a2-submission-readiness` from main `ef07fa8`; original worktrees remain unchanged.
- **Implemented:** A2 EDA page hides suppressed/unavailable/unknown-status chart and
  narrative data, exposes honest empty states, and removes misleading before-training copy.
  Added 9 page cases and 3 real FastAPI-to-artifact workflow cases; corrected obsolete A2
  module descriptions. Replaced obsolete PR #25 Git-object/metadata adapters with mandatory
  native Full/A3 preprocessing tests (6 passed, 1 optional-model skip). Only A2 source/tests
  and accompanying documentation changed.
- **Verified:** Fresh final-candidate Python 3.11 pinned full backend 1795 passed, 16 skipped, no failures
  or deselections (4 third-party warnings). All 17 direct pins match; pip check, full Ruff,
  changed-file formatting, whitespace and generated OpenAPI parity pass. Frontend 99 passed,
  ESLint/Prettier/build pass, existing large Plotly chunk warning. PR #40 actual-module
  compatibility: 309 passed, 1 symlink skip; isolated temporary harness, no main adoption.
  Dependencies unchanged;
  existing identical-lockfile frontend tooling reused. Skips: 11 absent optional LangGraph,
  absent UCI fixture, Windows symlink permission, 3 uncached TabPFN model tests.
- **Real flow:** Upload/setup/quality/acknowledgement -> LR job -> persisted Full artifact
  -> verified Train/identities -> internal synthetic-policy EDA/charts across 3 strategies;
  repeated membership/transforms, train-only learned parameters, no refit, PII exclusion
  and dataset-mutation rejection asserted. Public EDA remains 422 before training and
  suppressed afterward; internal demo tests do not establish production lifecycle adoption.
- **External blocker:** Actual A4 load_run rejects a freshly trained calibrated LR with
  `SessionCorrupted: This saved score type is unsupported.` The legacy loader also expects
  ColumnTransformer and replays membership; Kareem/Islam own reconciliation. Pending A4
  PR #37 (a96c5b4) already implements intended reader/calibrator recovery fixes; integrate
  and verify that work rather than duplicating it. Score API is
  still a 501 stub. No A4 implementation was changed or failure hidden as a passed test.
- **Coordination:** PR #40's backend/frontend/GitGuardian checks are green; marked Ready
  for Review with Islam retained. Posted explicit compatibility/lifecycle handoff. User
  confirmed no A3/A6 policy/manifest/version approval exists. Exact proposed decisions,
  demo-only options and file ownership are in A2_SUBMISSION_READINESS.md.
- **Conditional PR #37/#40 compatibility:** Fresh combined backend 2101 passed, 21 skipped,
  no failures; frontend 110 passed, lint/build passed. Exact heads and test-only reader
  conflict reconciliation are documented in A2_SUBMISSION_READINESS.md. Native A2 guards
  and all actual A3/A4/API regressions pass with the shared loader. PR #37 still has merge
  conflicts and Islam's Changes Requested review; no A4 branch, main or PR implementation
  was changed. This does not enable pre-training lifecycle/disclosure or approve #37.
- **Publication authorization:** User approved a separate Draft PR for this exact ten-file
  candidate, including the isolated branch exception. No #40 implementation/test duplication;
  production APIs, dependencies, A3/A4/A5/A6 implementations remain unchanged.
  Pending lifecycle acceptance gates are mapped to preserved prototype tests in
  A2_SUBMISSION_READINESS.md; they are not approved or adopted by this publication.
- **Next:** Review this A2-only candidate. Islam reviews #40; Islam/Kefah approve and adopt
  authoritative pre-training lock/revision policy and explicit disclosure. A5 reviews cloud
  projection, Kareem adopts current artifacts/calibration. T-017/T-018 cannot be completed
  until actual public EDA chart and browser workflow are verified with those integrations.

### Previous session (A2 identity follow-up, 2026-12-15; preserved)
### A2 review-fix verification (2026-12-15; preserved)
- **Date / scope:** 2026-12-15, Azzahraa (A2), authorized clean Draft follow-up to PR #38.
- **Fixes:** Recursive float signed-zero normalization preserves int/bool/text distinctions.
  Shared strict nonblank versions cover cohort fields, saved-run loading and analysis IDs;
  native-string checks run before Pydantic can coerce NumPy string scalars.
  Negative labels are validated with A3's existing matcher, then derived canonically from
  the observed class: numeric aliases agree; text is exact and booleans remain separate.
- **Identity boundary:** Selected ordered EDA roles belong to EDAAnalysisIdentity. The
  incidental order of trusted confirmed_features does not affect either digest. Role order
  itself remains meaningful for EDA feature IDs/chart order. Model settings are separate;
  saved dataset/split policy and actual membership remain bound to CohortIdentity.
- **Publication / branch policy:** The owner explicitly authorized this isolated
  `a2/identity-canonicalization-fixes` follow-up exception to the personal-branch workflow.
  It does not relax AGENTS.md's general branch rules, main protection, independent review,
  passing CI or non-force-push requirements. PR #38 remains merged; it is not reopened or
  edited. This follow-up remains Draft until the owner requests a peer-review handoff.
- **Review audit:** Islam's single summary review contains all five requests; GitHub
  returned zero inline comments/threads. No review was dismissed or thread resolved.
- **Verification:** Fresh final candidate on this worktree: Python 3.11.15, all 17
  direct pins match, full backend 1792 passed / 16 skipped / zero failures or deselections
  (4 third-party deprecation warnings, 252.73s). Includes 861 A2/A3 compatibility cases,
  354 cases in the two modified identity/adapter test files, 51 API/tool cases and two
  OpenAPI checks. Ruff backend/scripts, changed-file format, whitespace and pip check
  passed; generated OpenAPI unchanged. Skips: optional LangGraph (11), absent UCI data,
  Windows symlink permissions and uncached real TabPFN weights (3). No dependency or
  other-owner implementation changes. Previous source/intermediate results are historical.
- **Next:** Peer review of this separate Draft follow-up and passing GitHub CI before
  merge. Islam is the requested reviewer if GitHub permits Draft review requests; otherwise
  request his review at the Ready-for-Review handoff. No approval, review dismissal, inline
  resolution or merge is performed. Production lifecycle/cloud work stays separate.

### Previous session (A2 reconciliation, 2026-12-15; preserved)
- **Date / scope:** 2026-12-15, Azzahraa (A2), authorized reconciliation on PR #38 branch.
- **Done:** Created `refs/backup/a2/pr38/pre-main-20261215-0a4fcb3`; merged main `257c25b`.
  Resolved only CHANGELOG.md by retaining both full entries in date order. Nataly's
  T-031/T-032 updates, streaming implementation/UI and architecture are unchanged from main.
- **Contracts / scope:** A2 recovery/identity source/tests unchanged from `0a4fcb3`; no
  public API, A3 training, identity policy or old integration prototype changes. Generated
  OpenAPI equals the checked-in contract. Other worktrees and both stashes preserved.
- **Verification:** Existing Python 3.11.15, all 17 direct pins matched and pip check clean.
  Full backend: 1686 passed, 16 skipped, zero failures/deselections, four third-party warnings.
  Includes 755 A2/A3 compatibility cases, 51 API/tool cases and two OpenAPI checks.
  Skips: 11 optional LangGraph, absent UCI data, Windows symlink permission and three
  uncached TabPFN weight cases. Ruff backend/scripts, ten A2 files' formatting and
  whitespace passed. No dependency changes; frontend verification is delegated to PR CI.
- **Next:** Publish the validated merge reconciliation on #38; retain Islam's review request.
  #29 stays closed. Production cohort lifecycle and cloud-disclosure adoption remain separate.

### Previous session (A2 publication, 2026-12-14; preserved)
- **Date / author:** 2026-12-14, Azzahraa (A2), authorized clean feature branch from `902292b`.
- **Done:** Reconciled validated Train snapshot reuse with main's complete Full reader.
  Defensive optional-frame validation, saved iloc order, index labels and final byte checks
  are retained; schema, writer, historical readers and A3 implementation are unchanged.
- **Identity slice:** Added separate pure CohortIdentity/EDAAnalysisIdentity types and
  `load_full_cohort`, returning a verified saved-run identity, exact Train copy and EdaContext.
  Native stratified/group/chronological composition reaches the real EDA core/charts.
- **Checks:** Python 3.11.15, all 17 direct pins match. Full backend: 1673 passed, 16 skipped,
  4 third-party deprecation warnings, zero failures/deselections. Included: 755 A2/A3
  compatibility cases (162 recovery/composition; 272 identity cases), plus 51 API/tool cases.
  Skips: 11 optional LangGraph, absent UCI data, Windows symlink permission, 3 uncached
  real-TabPFN weight cases. Ruff, ten changed Python files' formatting and whitespace passed.
  No dependencies, frontend, API/schema or other-owner implementation changed.
- **Next / limits:** Review/adopt the two A2 commits; PR #29 remains open/Draft. This replaces
  its unpublished remaining recovery/identity work. No pre-training manifest, lock lifecycle,
  API/cloud integration or production-policy approval is included. T-017 stays IN_PROGRESS.

### A2 identity interfaces and provisional contract
- Review corrections retain identity format 1 and `sieve-python-json-v1`. Float signed
  zero and validated numeric negative-label aliases now have one canonical spelling; this
  corrects previously noncanonical hashes. Derive new cohort/analysis IDs together from
  verified saved artifacts; no historical artifact or existing stored identity is rewritten.
  Valid nonblank version identifiers keep their exact spelling; no new version grammar or
  production policy tag is invented. Consumers use the verified target labels returned by
  the adapter when constructing EDA roles.
- `load_train_rows(store, session_id, run_id, *, source_frame=None) -> DataFrame` retains
  the existing public contract. Positions are saved iloc membership; original labels/order
  survive. V1 remains inspectable but cannot recover Train rows without source provenance.
- `load_full_cohort(store, session_id, run_id, config, *, semantics_version,
  sufficiency_policy_version, source_frame=None, negative_label=None) -> LoadedFullCohort`
  reads real persisted Full artifacts. Trusted config is checked against saved target/group/time
  roles and actual class semantics; thresholds come from the artifact, not today's defaults.
  The result exposes `identity`, isolated `train_rows`, `context`, and
  `analysis_identity(columns, options, *, computation_version) -> EDAAnalysisIdentity`.
- Format 1 uses domain-separated SHA-256 over `sieve-python-json-v1` canonical JSON (not
  RFC 8785): sorted object keys, ordered arrays, explicit defaults, strict finite scalars.
  Cohort identity binds bytes/frame provenance, target semantics, effective split/threshold
  policy and ordered Train/outer-valid/calibration/selection/test/excluded membership.
  Analysis identity links that digest to approved roles/exclusions, EDA options/limits and
  disclosure identity. Model parameters and unrelated UI state belong to neither identity.
- Provisional A3/A6 decisions: production semantic/sufficiency/computation version values,
  adopting this Python canonicalization/payload version, trusted config authority and eventual
  pre-training lifecycle/storage. No runtime tag, deployment disclosure minimum or lock policy
  is invented. Hashes prove content consistency, not authorization, active-session authority or
  consistency with separate model metadata. Train rows can contain PII and remain local;
  A5 disclosure approval and repeated-query safeguards are separate integration work.

### Previous session (A3, 2026-12-12; preserved)
- **Date / author:** 2026-12-12, Islam (area A3, branch `islam.dev`, PR #34).
- **Done:** Scoped PR #34 to A3-only after Kareem's review (reverted A4/A5/A6 files to `origin/main`). Keeps A2 PR #25 (`full_level=True`) and PR #26 (T-015 `ModelPreprocessor`) wiring in `backend/app/ml/`, `fit_mode` persistence, `app.ml.legacy_compat` re-exports (`StringCategoryCaster.__module__ == "app.ml.contracts"`), T-037 deterministic 95% bootstrap CIs (`ModelsPage.jsx` + additive `docs/openapi.json`), `RunMetadata` `dataset_fingerprint` + `split_class_balance`, `evaluation.json` selection invariants, `test_ml_artifact_contract.py`, and `docs/A3_ARTIFACT_CONTRACT.md`.
- **Tests:** Backend `ruff check backend/` clean, `ruff format --check` clean on all 25 A3 files, `pytest -q` → **1139 passed, 12 skipped**. Frontend `npm run lint`, `npm test` → **11 files / 83 passed**, `npm run build` passed.
- **Files changed:** `backend/app/ml/*`, `backend/app/schemas/{experiment,workflow}.py`, `backend/tests/{test_ml_*,test_split}.py`, `frontend/src/pages/Models/ModelsPage{.jsx,.test.jsx}`, `docs/{openapi.json,A3_ARTIFACT_CONTRACT.md,PROJECT_CONTEXT.md}`, `TASKS.md`, `CHANGELOG.md`.
- **Next step:** Review/merge PR #34 with Kareem and Azzahraa, run joint A3/A4 checks against Kareem's multi-model loader and two older LR golden fixtures, and run the TabPFN `fit_preprocessors` vs `fit_with_cache` re-benchmark on the final T-015 pipeline.
- **Open issues:** Main's A4 `loader.py` is still LR v1.0-only until Kareem's A4 PR merges; two external older LR golden fixtures are not on `main` (unverified here); live TabPFN `fit_with_cache` benchmark pending.

### Previous session (A6, 2026-12-12; preserved)
- **Date / author:** 2026-12-12, Kefah (area A6, branch `kefah.dev`).
- **Done:** Adopted Azzahraa's T-017 EDA core, added an A6 adapter for the active saved training
  cohort, persisted and invalidated active-cohort metadata, wired `run_eda` through registry/API,
  added additive EDA status/provenance fields, and prevented null rates from rendering as 0%.
- **Tests:** Backend `1219 passed, 17 skipped`; frontend `84 passed`; Ruff, ESLint/Prettier and
  production build passed.
- **Files changed:** EDA core/adaptor/schema/tool/API documentation and tests, session metadata,
  training active-cohort publication, frontend EDA display, OpenAPI and task docs.
- **Next step:** Coordinate the approved disclosure policy and shared config hash/cohort contract,
  then add chart release and repeated-query safeguards. PR #29 may be closed if this integration
  supersedes its core-only scope; no PR was merged by this session.
- **Date / author:** 2026-12-12, Kefah (area A6, branch `kefah.dev`).
- **Done:** Added T-048 heavy-operation serialization: training jobs acquire a shared process lock;
  direct expensive work can use `JobManager.heavy_operation()`. Updated A6/shared task statuses
  and refreshed the stale PR list after PR #28 merged.
- **Tests:** `backend\.venv\Scripts\python.exe -m pytest -q --basetemp=test-temp\full-a6-2026-12-12`
  → **751 passed, 15 skipped, 2 warnings**. `backend\.venv\Scripts\ruff.exe check .` passed;
  changed-file `ruff format --check` passed.
- **Files changed:** `backend/app/core/jobs.py`, `backend/app/ml/train.py`,
  `backend/tests/test_jobs.py`, `docs/ARCHITECTURE.md`, `TASKS.md`, `docs/PROJECT_CONTEXT.md`,
  and `CHANGELOG.md`. No dependencies or API schemas changed.
- **Next step:** Have A4 wrap SHAP/scoring work in the shared guard; unblock A6 E2E/demo/usability
  after T-028, then complete report/slides/rehearsal when verified evidence and team availability arrive.
- **Additional 2026-12-12 work:** Inspection and implementation completed locally for export authority,
  mock Random Forest parity, independent T-017 aggregate EDA components, and duplicate heavy-job
  rejection. Azzahraa's PR #29 EDA core (`eda_types.py`, `eda_core.py`, `eda_charts.py`) is now the
  authoritative independent implementation; the earlier local `eda.py` duplicate was removed.
  PR #25 was not changed. The effective config/config hash and full EDA API wiring remain
  awaiting the team decisions documented in this task handoff.
- **Open issues:** PRs #25, #26 and #29 remain open. T-036/T-039/T-042 depend on T-028; T-042 needs
  participants. T-043–T-045 need verified evidence and team inputs.

### Previous session (A3, 2026-12-11; preserved)
- **Date / author:** 2026-12-11, Islam (area A3, branch `islam.dev`).
- **Done:** Synced `islam.dev` with `origin/main` (`9faca2a`, containing merged PR #27 `8cecff5` and
  PR #22 `9faca2a`); widened `train_tabpfn_run` error re-raise in `backend/app/ml/train.py` from
  `ValidationFailed` to `AppError` so `SessionCorrupted`/`SessionExpired` propagate instead of
  becoming TabPFN skips, with a new regression test in `backend/tests/test_ml_tabpfn.py`; refreshed
  stale status summary and A3 rows in `TASKS.md`, top status blocks in `docs/PROJECT_CONTEXT.md`,
  and `CHANGELOG.md` (reflecting A4 `kareem.dev` integration state accurately).
- **Tests:** `cd backend && .venv/bin/python -m pytest` → **749 passed, 12 skipped, 7 warnings**
  (161 A3 backend tests passed; 11 skips for optional `langgraph`, 1 skip for local UCI data);
  `cd backend && .venv/bin/ruff check . ../scripts` → `All checks passed!`;
  `cd backend && .venv/bin/ruff format --check app/ml/train.py tests/test_ml_tabpfn.py` →
  `2 files already formatted`; `backend/.venv/bin/python scripts/export_openapi.py && git diff --exit-code docs/openapi.json` →
  `14 paths`, zero diff; `cd frontend && npm run lint && npm test && npm run build` → lint passed,
  **11 files / 82 passed**, Vite build passed.
- **Files changed:** `backend/app/ml/train.py`, `backend/tests/test_ml_tabpfn.py`, `TASKS.md`,
  `docs/PROJECT_CONTEXT.md`, `CHANGELOG.md`. Zero new dependencies or OpenAPI changes.
- **Next step:** Review/merge this small PR from `islam.dev` into `main`; once A2 PR #25 (`full_level`)
  and PR #26 (`T-015`) merge, adopt `full_level=True` and A2 preprocessing in A3, then run final
  compatibility checks and the TabPFN re-benchmark jointly with A4.
- **Open issues:** PR #25 (`codex/a2-t016-full-level`) and PR #26 (`codex/a2-t015-preprocessing`) are
  open and CI-green, awaiting review/merge; Explain page, Global/Local SHAP, and Score page
  (`T-025`/`T-027`) are implemented and tested on `kareem.dev` (with `load_validation_rows` in
  `explain/history.py`) and await merge to `main`; `temporary_prepare_split` is retained only for
  Legacy LR Replay of older runs (removal to be coordinated with A4 later); `T-021` awaits team
  confirmation, `T-024` `MUST` priority stays `[ASSUMPTION]`, and `T-037`/`T-038` are proposed for
  deferral.

### Previous session (preserved)
- **Date / author:** 2026-12-10, Kefah (area A6, branch `kefah.dev`, merged in PR #24 `6c0c77f`).
- **Done:** Synced `origin/main` through PR #20 and landed the T-034 export-findings fix (`export.py`,
  `builtin.py`, `tests/test_api.py`: 42 passed, Ruff clean).

## A6 handoff before PR #24 merged
- **Date / author:** 2026-12-10, Kefah (area A6, branch `kefah.dev`).
- **Done:** Synced `origin/main` through PR #20 and retained the T-034 export-findings fix.
- **Tests:** `cd backend; .venv\Scripts\python.exe -m pytest tests/test_api.py -q --basetemp=test-temp\pr-t034-export`
  → 42 passed, with a Starlette/httpx deprecation and a Windows pytest-cache warning.
  `cd backend; .venv\Scripts\ruff.exe check app/core/export.py app/tools/builtin.py tests/test_api.py`
  → all checks passed.
- **Files changed:** T-034 export service/tool/test and related changelog, task, and project-context
  notes; merged changes from `origin/main`.
- **Next step:** Open a PR for the T-034 fix and the related A6 documentation/shell updates.
- **Open issues:** The fix is on `kefah.dev` but is not yet in `main`; see `TASKS.md` for other
  remaining work.

## Repo map
```
AGENTS.md  CLAUDE.md  README.md  THIRD_PARTY_NOTICES.md  TASKS.md  CHANGELOG.md  .gitignore  .env.example
docs/       BRD.md  ARCHITECTURE.md  PROJECT_CONTEXT.md  detection_evaluation.md (generated)  openapi.json (generated, 14 paths)
report/     capstone final report (.docx, T-043)
backend/    pyproject.toml (pytest + ruff config)  requirements{,-dev,-agent,-optional}.txt
  app/      main.py  config/  core/  api/v1/  schemas/  tools/  data/  ml/  explain/  scoring/  agent/
  tests/    test_*.py  fixtures/*.csv (generated by scripts/make_fixtures.py)
frontend/   package.json  vite.config.js  eslint.config.js  .prettierrc.json  .env.mock  index.html
  src/      main.jsx  app/  api/ (client.js, errors.js, mocks/)  components/  hooks/  pages/  test/
scripts/    setup.py  dev.py  make_fixtures.py  export_openapi.py  download_leadforge.py  evaluate_detection.py  _common.py
.github/    workflows/ci.yml  pull_request_template.md  CODEOWNERS (placeholder)
storage/    session data at runtime (gitignored, created on first run)
```

## Commands (run from the repo root unless noted)
| Purpose | Command |
|---|---|
| Install everything | `python scripts/setup.py` (add `--with-agent` as needed; TabPFN is installed by default) |
| Start backend + frontend | `python scripts/dev.py` → http://localhost:5173, API http://localhost:8000/api/v1/health |
| Frontend only with mock data | `python scripts/dev.py --mock` (or `cd frontend && npm run dev:mock`) |
| Backend tests | `cd backend` then `.venv/bin/python -m pytest` (Windows: `.venv\Scripts\python -m pytest`) |
| Backend lint | `cd backend` then `.venv/bin/ruff check .` (Windows: `.venv\Scripts\ruff check .`) |
| Frontend lint / test / build | `cd frontend` then `npm run lint`, `npm test`, `npm run build` |
| Regenerate the API contract | `python scripts/export_openapi.py` |
| Regenerate fixtures | `python scripts/make_fixtures.py` |
| Dataset instructions | `python scripts/download_leadforge.py` |

## Environment variables
Backend (`backend/.env`): `SIEVE_STORAGE_ROOT`, `SIEVE_CORS_ORIGINS`, `SIEVE_LOG_LEVEL`,
`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (Qwen on Groq). Frontend (`frontend/.env.local`):
`VITE_API_BASE_URL`, `VITE_USE_MOCKS`. Template: `.env.example`. Never commit real values.

## Detected versions

| Where | Value |
|---|---|
| A6 verification machine | Windows x64, Python 3.11.9, Node.js 26.13.1, npm 11.20.0 |
| Bootstrap build environment (Linux) | Python 3.13.18, Node 22.23.5, npm 10.9.9 |
| CI environment | Python 3.11, Node.js 22 |
| Required | Python >= 3.11, Node.js LTS |
| Backend dependencies | Exact direct dependency pins |
| Frontend dependencies | package.json + package-lock.json (lockfileVersion 3) |

## Deadlines (Amman time)
Action Plan draft 2026-12-01, final 2026-12-05 · mentoring 3, 7, 14 Dec · final report + slides
+ WBS 2026-12-17 · pitch 18–19 Dec. Proposed milestones are in `TASKS.md`.

## Testing status (2026-11-25, bootstrap environment)
| Check | Result |
|---|---|
| `pytest` excluding `test_api.py` and `test_openapi_contract.py` | 52 passed, 6 xfailed (tagged stubs T-012, T-013, T-016, T-030) |
| `ruff check` (backend + scripts) | All checks passed |
| `test_api.py`, `test_openapi_contract.py` | NOT RUN: FastAPI and httpx could not be installed |
| Prettier `--check` on `frontend/src` | Passed |
| esbuild bundle of `src/main.jsx` and every test file | Passed (syntax and relative-import check only) |
| `npm run lint`, `npm test`, `npm run build` | NOT RUN: npm packages could not be installed |
| `python scripts/setup.py`, `python scripts/dev.py` | NOT RUN end to end (only `--help` smoke tests) |
## A6 session (2026-11-28 – 2026-11-29)

- **Owner:** Kefah (A6), branch `kefah.dev`.
- **Task:** T-010 — first real installation and M0 verification.

### Dependency & config setup
- Pinned direct backend dependencies in `backend/requirements.txt` and `backend/requirements-dev.txt` (verified on Python 3.11.9).
- 2026-12-09 (T-031): `httpx==0.29.0` moved from `requirements-dev.txt` to `requirements.txt`, because the chat endpoint imports the LLM client (`app/agent/llm_client.py`) at startup.
- Updated Vitest to `^4.1.12` and generated `frontend/package-lock.json` (lockfileVersion 3).
- Updated `.github/workflows/ci.yml` from `npm install` to `npm ci` with npm caching.
- Added `"endOfLine": "auto"` to `frontend/.prettierrc.json` so Prettier passes across Windows CRLF and Linux LF checkouts.
- Updated `.gitignore` for local environments and test artifacts (`backend/.venv311/`, `backend/.venv312/`, `backend/installed-packages.txt`, `backend/test-temp/`).

### Verification results

| Check | Result |
|---|---|
| `backend/.venv311` `pip check` | No broken requirements found |
| `backend/.venv311` `pytest --basetemp=test-temp` | 110 passed, 6 xfailed |
| `backend/.venv311` `ruff check . ../scripts` | All checks passed |
| `scripts/export_openapi.py` | Passed, 14 paths (matches `docs/openapi.json`) |
| `scripts/make_fixtures.py` / `download_leadforge.py` / `--help` | Passed (deterministic fixtures) |
| `frontend` `npm ci --dry-run` | Up to date |
| `frontend` `npm run lint` (ESLint + Prettier) | Passed (all 45 files) |
| `frontend` `npm test` | 6 files, 26 passed |
| `frontend` `npm run build` | Passed; Plotly large-chunk warning |

## A1 session (2026-12-08)
- **Date / author:** 2026-12-05 to 2026-12-08, Heba (area A1, branch `heba.dev`).
- **Done:** T-013 follow-up (PR #16, merged) and T-014 (PR #19, merged).
  - `backend/app/data/detection_eval.py` + `scripts/evaluate_detection.py` →
    `docs/detection_evaluation.md`: seeded benchmark, frozen held-out leakage set (committed in
    63a06e7 before any rule change), UCI Bank Marketing.
  - Recall-first leakage risk levels in `leakage.py` (`Finding.risk`).
  - Personal-data review step in Setup (`personal_data_columns`).
  - Earlier: T-006/T-008 fixes in PR #15.
  - 2026-12-07 (T-011/T-012): `GET /sessions/{id}` returns the saved `config`; Setup starts from
    it; Quality shows the setup used, skips columns left out of the model (except repeated IDs) and
    counts each severity. `pytest` 574 passed, `npm test` 68 passed, ruff, lint and build clean;
    checked in the browser.
  - 2026-12-08 (T-014): warning ticks are saved in the setup; training is refused on BLOCKERs or
    unaccepted WARNINGs; accepted warnings are in the experiment record and export. `pytest` 628
    passed, `npm test` 74 passed, ruff, lint and build clean; checked in the browser.
  - 2026-12-08 (T-014 follow-up, in review): `DashboardPage.jsx` (A6) counts only warnings not
    accepted yet and says "Not trained yet" instead of showing an error. `npm test` 82 passed.
- **Tests:** T-013 (2026-12-06): `cd backend; .venv/bin/python -m pytest` (after syncing with `main`): 556 passed, 1 xfailed; `ruff check . ../scripts`
  clean. `cd frontend; npm test`: 61 passed; lint and build passed. Report generated twice with
  identical output. Browser check: Setup review step with `pii_leads.csv`; Quality page risk
  levels with `leaky_leads.csv`.
- **Data:** UCI Bank Marketing in `data/uci-bank/` (gitignored, CC BY 4.0 verified 2026-12-05).
  The Bank Marketing tests are skipped when the file is absent (CI).
- **Next step:** Kefah reviews the dashboard follow-up. T-014 is done (with PR #18 merged in: `pytest` 660 passed, `npm test` 75
  passed). A teammate reviews the held-out set; add LeadForge
  `opportunity_*` columns to the evaluation once T-041 downloads it.
- **Open issues:**
  - The export's `quality_findings` is still empty, so the Export page lists accepted warnings by
    ID. Filling it would also send those findings to the cloud LLM (AGENTS §10): ask first.
  - Single-column AUC is in-sample, so columns with about 100 distinct values can look
    "unusually strong" by chance (`phone`, `postcode` in 2 of 5 seeded datasets).
  - Bank Marketing truth labels for `month`, `day_of_week`, `campaign` are an interpretation of
    the dataset notes.
  - A split column may not also be a confirmed feature (`[ASSUMPTION]`).
  - `train.py` (A3), `export.py` (A6) and `scoring/loader.py` (A4) still read the stored
    dataset with `parse_csv`.

## Capstone report session (2026-12-06, T-043)
- **Author:** Heba, branch `heba.dev`.
- **Done:** filled the cover page, Introduction and Project Execution of the SIC template in
  `report/SIC_AI_Capstone_Project_Final_Report_DataHolics.docx`. Sections 3–6 are blank.
  Docs brought in line with it. Documentation only; no tests run.
- **Next step:** write sections 3–6; update the yellow-highlighted text as work lands; look
  through the file in Microsoft Word (checked only in LibreOffice).
- **To agree with the team:** class imbalance (the report says no resampling or class weighting,
  as in the code; the mentor asked), and the held-out leakage set, which awaits a teammate's
  review before its result is quoted.

## A4 local backend (T-025, T-027)

The Python services implement local relative and calibrated scoring with optional grouped
SHAP factors for saved Logistic Regression, XGBoost and Random Forest v1.0 runs. Score and
Explain use the published selection through UI-only tools. Historical tree explanations require
saved v2 split provenance. Eligible LR runs can also use validated stratified replay.

### Supported artifacts and validation

- The loader supports `RunMetadata` and `ExperimentRecord` schema version 1 and the fitted
  temporary `ColumnTransformer` layout. Numeric columns use median imputation, with scaling
  for Logistic Regression.
  Categorical columns use string conversion, constant imputation, and one-hot encoding
  with unknown categories ignored by the encoder.
- Before loading binaries, the loader checks model version, run identity, ordered input schema,
  score type, seed, and consistency of the saved target and positive label. It checks fitted
  class order `[0, 1]`, feature dimensions, and the ordered transformed feature names and groups
  against the fitted pipeline. For XGBoost it also checks fitted booster state and the
  `binary:logistic` objective in the wrapper and booster. Random Forest requires a fitted
  single-output binary `RandomForestClassifier` and uses the same unscaled tree pipeline layout
  as XGBoost. Joblib binaries must come from trusted training storage.
- Calibrated runs require matching metadata and experiment calibration records and A3's
  run-bound Platt or isotonic artifact with a fitted estimator of the declared kind. Relative
  runs can include matching calibration candidate metrics in their experiment record and must
  have no calibrator artifact.
- Split reconstruction checks the saved dataset's SHA-256 fingerprint, split strategy, and class
  balance. Exact original row identity requires persisted indices or stable row references.
- Legacy relative LR replay requires the original A3 stratified splitter warning, three outer
  class-count entries, and the matching uncalibrated `validation` contract. Its two seeded
  stratified splits preserve the historical order without partitioning validation further. Current
  `validation_selection` runs require all five count entries. Both paths depend on the original
  CSV and compatible parser and splitter behavior. Group and chronological replay remain refused.

### Run resolution

- An explicit run ID bypasses `runs/evaluation.json` and uses the existing artifact validation.
  Otherwise, the shared loader uses the last published A3 selection. It checks the v1 winner,
  cohort, and experiment record before loading binary artifacts. The accepted bases are
  `validation` and `validation_selection`, and the selected record must match the published
  basis exactly. Invalid selections and valid all-skipped evaluations stop implicit resolution.
- If the evaluation file is absent, a single run directory can be used after normal artifact
  validation. Multiple directories, including incomplete ones, require an explicit run ID or
  retraining. A complete singleton from an interrupted first job can be indistinguishable from
  a genuine legacy singleton.
- An in-progress job leaves the previous published selection in effect. Concurrent jobs may
  publish in a different order from their start times. Model Comparison still applies its own
  legacy fallback when the evaluation file is absent, so it can display a winner for a legacy
  session that requires explicit selection for A4.

### Scoring

- The upload adapter validates CSV extension, size, encoding and structure before saving an
  unlabeled file under the session's `uploads/` directory. A single input column is supported
  when it matches the fitted run. Staged files are separate from the training dataset and expire
  with the session. A saved model that uses a column now marked as personal data must be retrained
  before scoring. A1/A3 still need a general stale-run policy for other setup edits.
- New leads must supply the saved model's required input columns. The service uses the fitted
  pipeline in transform-only mode. Invalid numeric text and infinities are rejected.
  Supported missing values pass to the fitted imputer. Extra columns are ignored and reported
  as `EXTRA_COLUMN` (INFO). Unseen categories produce `UNSEEN_CATEGORY` (WARNING).
  Columns with more than 50% missing values produce `HIGH_MISSING` (WARNING).
- The service validates transformed dimensions and binary prediction shape, finiteness,
  range, and row sums. It emits raw class-1 outputs as `relative_score` or applies the saved
  calibrator to those outputs and emits `calibrated_probability`. It ranks the emitted scores
  in descending order, using the original input position for exact ties, including isotonic
  ties. Duplicate leads keep their own positions and ranks. Prediction or calibration failures
  fail scoring with a fixed message.
- The service attempts factors for the final top 20 ranked leads by default, with up to three
  factors per lead. It selects grouped contributions by absolute magnitude, uses feature names
  to break ties, and includes only magnitudes above `1e-9`. LR factors share historical validation
  recovery with Explain. Verified v2 rows take precedence, and only absent artifacts permit
  eligible stratified replay. Factor failures, including damaged provenance, clear the entire
  batch's factors, preserve the ranking, return `TOP_FACTORS_UNAVAILABLE` (INFO), and log a fixed
  message. `factor_rows=0` skips split reconstruction and explainer construction.

### Explainability and errors

- A4 uses A2's v2 reader to match run, dataset, target, strategy, seed and class counts, then
  explains the full outer validation partition in its saved order. Calibration and selection
  membership is unavailable in this artifact. A damaged artifact stops the request. Missing
  artifacts permit eligible LR stratified replay only. The API's `row_index` starts at zero
  within validation order, and the page displays the same position starting at one.
- Global importance averages absolute grouped SHAP contributions over up to 500 validation rows.
  LR samples up to 100 validation rows for its background. Both samples use the run seed. The
  global plot and local list show up to 10 features. Local contributions retain their signs,
  and both explanations include `CAUSAL_DISCLAIMER`.
- `LocalExplanation.score` remains the raw class-1 score. The additive response fields describe
  the run, validation cohort and SHAP units and expose the base model output and any saved
  calibrated probability separately. The page compares run and session IDs before displaying
  a local result alongside the global view.
- Historical trees and tree scoring factors use exact path-dependent Tree SHAP. Scoring factors
  require only the fitted model and the new rows. XGBoost additivity checks target the base raw
  margin in log-odds (`atol=1e-5`, `rtol=1e-6`). Random Forest checks target the base class-1
  probability (`atol=1e-10`, `rtol=0`). Calibration affects ranking, while SHAP explains base
  model outputs. Both encoded and grouped sums are checked with float64 accumulation. LR grouped
  additivity against `decision_function` uses `atol=1e-6` and `rtol=0` for local explanations.
- The registry excludes both Explain tools from the agent. A run with a feature now marked
  personal data is refused before historical row recovery.
- Invalid requests raise `ValidationFailed`. Incompatible artifacts and invalid transformation,
  prediction, or explanation results raise `SessionCorrupted`. Library exceptions at these
  boundaries are translated to fixed messages with their underlying exception chain suppressed.

### Verification

- Independently verified 102 A4 cases and 19 A3 training regression cases for 121 combined
  passes. The run reported one existing Starlette/`httpx` deprecation warning. Ruff passed
  across the backend and scripts.
- A read-only saved-run smoke check verified LR v1.0 compatibility with seven original
  features and 23 transformed features. Three scored leads retained duplicates, ranked
  correctly with relative scores, and returned optional SHAP factors. Global and local
  explanations passed, including public base-value and model-score consistency, grouped
  additivity across three validation rows, both causal disclaimers, and rejection of an
  invalid local row position.

### Pending integration

- A3 production training still needs to write the exact fitted run's v2 split artifact. The
  current writer leaves new XGBoost and RF runs ineligible for historical explanations. The
  persisted-artifact tests train A3 estimators using the exact split saved by A2.
- Score uses the existing multipart `file` contract with a synchronous `ScoringResult` and
  worker-thread dispatch. TabPFN scoring remains outside the integrated model set.

## Team sessions before A2 synchronization
- **Date / author:** 2026-11-29, Kefah (area A6, branch `kefah.dev`).
- **Done:** Clarified in the README and project context which capabilities are on `main`, which
  workflow features remain incomplete, and that mock fixture results are not real model results.
- **Tests:** Documentation-only update; tests not run.
- **Files changed:** `README.md`, `CHANGELOG.md`, and `docs/PROJECT_CONTEXT.md`.
- **Next step:** Continue remaining A6 items from `TASKS.md`; T-036, T-039, and T-042 depend on
  T-028, while T-040 awaits the WBS template. PR #7 still needs another teammate's review.
- **Open issues:** Branch protection and area owner GitHub usernames require repository administrator/team input. T-040 remains blocked by the missing WBS template.
- **Date / author:** 2026-12-11, Islam (area A3, branch `islam.dev`).
- **Done:** Synced `islam.dev` with `origin/main` after PR #23 (`9923612`, A2 T-016 split wiring merged) and hardened the A3 publish phase in PR #27 (including fixes for Kareem's review findings): (1) replaced bare callable identity (`split_builder is prepare_split`) in `backend/app/ml/train.py` with `_resolve_a2_split_builder`, unwrapping `functools.partial`, `__wrapped__` (`functools.wraps`), and `unittest.mock` `_mock_wraps` layers while forwarding compatible bound keyword arguments (such as `ratios`) to `prepare_run_split` so wrapped A2 split builders persist `runs/<run_id>/split.json` and set `split_artifact_ref`; (2) added a final raw-byte dataset fingerprint recheck (`_verify_dataset_unchanged`) right after model/pipeline/calibrator serialization and before publishing `baselines.json`/`evaluation.json`; (3) added `best_effort_remove_paths` (with explicit empty-dir tracking) and `best_effort_restore_bytes` in `backend/app/ml/storage.py`, guarded temp-file unlink errors inside `atomic_write_joblib` so original write errors are never masked, moved `calibrator` validation before binary writes in `save_run_artifacts`, and wrapped the `train_models_job` publish phase so failures remove newly created files and empty run directories (including after a failed first `split.json` replace) and atomically restore previous `baselines.json` contents if retraining fails while publishing `evaluation.json` (or remove newly created `baselines.json` if none existed before) without touching prior runs or masking the triggering exception. Added 9 focused tests (12 test cases, 23 total) in `backend/tests/test_ml_split_wiring.py`. No schema/contract or OpenAPI changes; did not touch `full_level=True` or `split_artifact_ref` contract (waiting on A2 PR #25).
- **Tests:** `cd backend && .venv/bin/ruff check . ../scripts` (`All checks passed!`) and `cd backend && .venv/bin/ruff format --check app/ml/storage.py app/ml/train.py tests/test_ml_split_wiring.py` (`3 files already formatted`); `cd backend && .venv/bin/python -m pytest tests/test_ml_split_wiring.py -v` (`23 passed in 39.04s`, including wrapped `partial`/`wraps`/`Mock` builders, post-serialization dataset mutation, failed retrain `baselines.json` restoration, failed first `split.json` empty-dir cleanup + export health, `atomic_write_joblib` temp-unlink non-masking, and cleanup `OSError` non-masking); `backend/.venv/bin/python scripts/export_openapi.py && git diff --exit-code docs/openapi.json` (`Wrote docs/openapi.json (14 paths)`, zero diff); full `cd backend && .venv/bin/python -m pytest` (`695 passed, 1 skipped, 7 warnings in 238.70s (0:03:58)`); `cd frontend && npm run lint && npm test && npm run build` (ESLint/Prettier passed, `11 files`, `82 passed` in `20.87s`, Vite build `1m 4s`).
- **Files changed:** A3: `backend/app/ml/storage.py`, `backend/app/ml/train.py`, `backend/tests/test_ml_split_wiring.py`; docs: `docs/PROJECT_CONTEXT.md` (Islam's block only), `CHANGELOG.md`. Zero new dependencies.
- **Next step:** Re-review PR #27 (`islam.dev` -> `main`) with Kareem (`kareemAL-Harkeh`) and Azzahraa (`AzzahraaAdra`) and merge with "Create a merge commit"; monitor A2 PR #25 (`codex/a2-t016-full-level`) and A2 T-015 (`preprocess.py`) so A3 can retire the remaining `# TEMPORARY` adapters in `backend/app/ml/contracts.py`.
- **Open issues:** A2 T-015 (`preprocess.py` stub) remains `NOT_STARTED`/`UNASSIGNED` on `main`; A2 PR #25 (`codex/a2-t016-full-level`) for persisted 50/50 calibration/selection partitions is open and unmerged; A4 retains `temporary_prepare_split` until legacy LR compatibility is secured; `T-021` awaits team confirmation and `T-024` `MUST` priority stays `[ASSUMPTION: to confirm with the team]`.

- **Date / author:** 2026-12-02, Kareem (area A4, branch `kareem.dev`).
- **Done:** Implemented, hardened, and documented local LR v1.0 scoring, ranking, and
  grouped SHAP services for T-025 and T-027.
- **Tests before synchronization:** Full backend suite: 295 passed, 4 xfailed.
  Backend and scripts Ruff passed. Read-only saved-run scoring and explanation checks passed.
- **Synchronization:** Merged `origin/main` at `58f9187` into `kareem.dev` (`c090fc7`),
  preserved the incoming T-013 changes, resolved the changelog conflict, and verified
  that all eight A4 source and test files remained unchanged.
- **Tests after synchronization:** Full backend suite: 348 passed, 2 xfailed
  (T-016 and T-030), and one existing Starlette/httpx deprecation warning in 66.50s.
  Pytest and backend/scripts Ruff both exited with code 0. The working tree remained
  clean, and the Git diff whitespace check passed.
- **Next step:** Push `kareem.dev` and open the A4 pull request into `main` for review.
- **Open issues:** XGBoost, calibration, persisted split identity, selected-model resolution,
  and API, agent, job, and frontend integration remain pending.

## Previous A2 session - synchronization (T-016)
- **Synchronization:** Fast-forwarded azzahraa.dev from 58f9187 to a5cd5b3, then applied the verified safety stash without popping it.
- **Safety backup:** ba2606cb99cbd6d207ba6baa4467456466bdb36e remains retained.
- **Preservation:** Incoming team history and the complete A2 handoff are retained. Earlier branch counts and fetch status below are historical snapshots at `58f9187`, superseded by the successful synchronization to `a5cd5b3`.

- **Date / author:** 2026-12-03, Azzahraa (A2, `azzahraa.dev`; baseline `58f9187`).
- **Done:** T-016 service, A3-compatible injectable builder, and per-run split artifacts.
  A2 implementation is ready for owner integration; this does not activate production training.
  Explicit group/time selection only; both selected is rejected. `SplitRatios` configures
  internal 60/20/20 defaults. Positions always refer to original parsed CSV rows (`iloc`),
  including after missing-target exclusions; equal timestamps stay together. Naive timestamps
  are interpreted as UTC. Missing group IDs/invalid times, insufficient classes, and exact
  raw-row copies across partitions raise safe validation errors. No automatic group inference.
- **Artifacts / A3-A4 handoff:** Call `prepare_run_split(original_df, config, store=store,
  session_id=session_id, run_id=run_id, seed=seed)` from `app/data/split_prepared.py` with
  an A3-allocated run ID and original parsed session frame. It partitions once, builds the
  existing `PreparedSplit`, saves that same split, and returns `(prepared, artifact_reference)`.
  Train on the returned prepared data with the same run ID. `prepare_split` remains available
  as the existing non-persisting injectable builder. No shared model schemas were changed.
  Artifacts use existing path validation and atomic writes at `runs/<run_id>/split.json`.
  Schema v2 preserves the raw CSV fingerprint plus a SHA-256 of ordered source columns,
  dtypes, and typed values captured at split creation; saving rejects a changed/reordered
  frame. Original positions include the effect of missing-target exclusions. V1 metadata
  remains inspectable, but row recovery rejects its unverifiable source provenance.
  `load_validation_rows(store, session_id, run_id)` checks both fingerprints and returns
  exact original validation rows in saved order. It never regenerates split membership.
  Raw class counts are in the artifact; `PreparedSplit` counts are encoded as 0/1.
- **Tests / PR preparation:** Previous local verification: full backend 314 passed, 1 xfailed
  before the final entry-point addition; final targeted split/stub/A3 suites 103 passed,
  1 xfailed (T-030). Those used the existing ignored `.venv` (Python 3.11.15, pandas 3.0.2,
  numpy 2.4.4, sklearn 1.8.0, httpx 0.28.1), not the repository's exact direct pins.
  A separate ignored `backend/.venv311` was created without system site packages for
  `pip install -r backend/requirements-dev.txt`. The initial network-enabled installation
  timed out downloading pandas 3.1.1 (files.pythonhosted.org ReadTimeoutError). A retry
  with a longer timeout also remained in the pandas download and was stopped; the isolated
  environment contains only pip/setuptools. Subsequent retries with a 60-second timeout
  and three retries also failed with a pandas download ReadTimeoutError. Local exact-pin
  pytest was NOT RUN because of network timeouts; no dependency versions were changed.
  Exact-pinned verification via GitHub CI is pending and the full backend CI must pass
  before merge. CI uses Python 3.11, installs `requirements-dev.txt` (including XGBoost
  and SHAP through `requirements.txt`), and runs the full backend `pytest` suite.
  Post-sync A2 verification at `a5cd5b3` used the existing non-pinned environment:
  `cd backend; ..\.venv\Scripts\python.exe -m pytest tests/test_split.py tests/test_stub_contracts.py --basetemp=test-temp/sync-a5cd5b3-a2 -q`
  returned **84 passed, 1 unrelated xfailed (T-030)**. The broader local training test
  run failed because XGBoost was unavailable; full-suite collection was blocked by
  missing SHAP. These local environment failures do not establish a passing full suite.
  Ruff 0.17.6 (the pinned Ruff version) passed for all T-016 Python files in the existing
  environment; formatting and git diff --check passed. No production code changed during
  PR preparation. The existing environment and requirements files are unchanged.
- **Files changed:** `app/data/split.py`, new `split_artifacts.py` and `split_prepared.py`,
  `tests/test_split.py`, T-016's test in `test_stub_contracts.py`, own task row, changelog, this block.
- **Next step / integration dependencies:** Current `SessionConfigRequest` lacks A1's approved
  `group_column`/`time_column` fields (`extra="forbid"`); A1 config PR is absent from this checkout.
  A3 `train_models_job` still defaults to `temporary_prepare_split`, forwarding no group/time
  inputs and saving no split artifact. A3 must wire `prepare_run_split`, provide its own run
  IDs, and keep model/baseline/evaluation membership consistent. A1 must receive/store both
  optional split fields; their combined use is rejected only by the A2 splitting layer.
  The newer cached `origin/main` A4 consumer (`rebuild_split`) still regenerates the temporary
  split. A4 must consume saved positions when A3 switches to A2; identical seeds and class
  counts alone can still yield different validation rows. Coordinate these production changes.
  Quality blockers (including row/minority-count defaults) are not enforced by the current
  training path; that eligibility policy/gate remains with A1/A3. No threshold was changed.
  **Historical branch snapshot at `58f9187` (before synchronization):** HEAD was 13 commits
  behind cached `origin/main` and 47 commits ahead of `origin/azzahraa.dev`; all 47 were
  already reachable from cached main, with no unique unpublished commits. Live remote
  verification failed at that historical checkpoint. These counts are not current:
  synchronization to `a5cd5b3` succeeded and post-sync A2 tests are recorded above.
  No A1/A3/A4-owned code, shared architecture, or API contracts changed; T-016 remains
  IN_PROGRESS for external integration. At the pre-submission checkpoint, no commit,
  push, branch switch, or PR creation had been performed for the A2 changes.


## Last session - A2 Full Level extension (T-016)

- **Date / owner / baseline:** 2026-12-10, Azzahraa (A2), isolated
  `codex/a2-t016-full-level` from fetched `origin/main` at `0deec7a`. PR #23's newer
  A3 contracts were inspected at `6f18dce` but remain unmerged and were not copied into
  this branch. Historical initial-implementation snapshot: `azzahraa.dev` was `8be84dc`.
  Final hardening preflight found it at `708898b` and preserved it; safety stash `ba2606c`
  remains retained. Worktree creation under `backend/test-temp` failed on Windows ACLs;
  the authorized isolated branch was used instead. This follows the current teammate
  instruction's exception to AGENTS.md's usual personal-branch workflow.
- **Architecture:** Existing outer APIs keep their default behavior. Explicit
  `full_level=True` preserves train/outer-valid/test positions and divides outer valid
  50/50 into calibration/selection. Default effective proportions are 60/10/10/20;
  outer `SplitRatios` remain internal settings. Groups are assigned once and stay
  intact. Time boundaries use only ordered UTC timestamps and requested sizes (earlier
  boundary on a distance tie), without outcome-guided retries. Equal timestamps stay
  together; missing/invalid times and infeasible partitions fail clearly. No records
  are deduplicated or modified. All six effective partition pairs are duplicate-checked.
- **Operational minimums:** Read the existing `min_split_class_count` (20 positives AND
  20 negatives) and `min_split_groups` (5 for group splits) from the configured
  `Thresholds`. Counts are checked after fixing membership; unsuccessful assignments
  are rejected rather than searched again. A2 has no global 1,000-row cutoff. Full
  artifacts save the minimums used; historical recovery validates that snapshot rather
  than invalidating old runs when current settings change. A3's sufficiency gate and
  calibration-size warning remain unchanged and must still run in production.
- **Artifacts:** `runs/<A3 run_id>/split.json` remains schema v2 with the unchanged outer
  membership and source/CSV fingerprints. Additive optional fields are `calibration`,
  `selection`, `positive_label`, `full_level_thresholds`, `effective_partition_sizes`,
  `effective_class_balance`, `effective_group_counts`, and
  `effective_duplicate_overlap_counts`. Both inner memberships and Full diagnostics are
  required together for Full artifacts. Outer class counts keep raw labels; effective
  counts encode the configured positive class as `1` and the other class as `0`.
  Historical outer-only v2 JSON shape is preserved. The updated reader accepts historical
  v2 files; old reader binaries using extra="forbid" need this update before reading
  new Full fields. Existing artifacts are never automatically upgraded or overwritten.
  V1 metadata remains inspectable; its unverified source still prevents row recovery.
- **Artifact-write hardening:** After fingerprint/metadata validation, the writer explicitly
  tracks successful creation of `runs/` and the run directory. On failure it attempts only
  non-recursive removal of those newly created empty directories, in reverse order.
  Existing directories (including empty ones) and all existing/concurrently published
  artifacts are preserved. Cleanup errors do not replace the original write exception.
  Atomic JSON replacement and provenance checks remain unchanged.
- **A2 interface / Islam handoff:**

  ```python
  from app.data.split_prepared import prepare_split_with_provenance
  from app.data.split_artifacts import save_split_artifact, load_split_artifact

  prepared, split_result = prepare_split_with_provenance(
      original_df,
      target_column=config.target_column,
      positive_label=config.positive_label,
      confirmed_features=list(config.confirmed_features),
      group_column=config.group_column,
      time_column=config.time_column,
      seed=seed,
      full_level=True,
      thresholds=thresholds,
  )
  # Keep the existing A3 sufficiency gate, then train every model on `prepared`.
  # After training succeeds, reuse `split_result` for each A3-allocated run_id:
  ref = save_split_artifact(store, session_id, run_id, split_result)
  artifact = load_split_artifact(store, session_id, run_id)
  ```

  `prepared.X_cal/X_sel`, `y_cal/y_sel`, and `cal_indices/sel_indices` are populated;
  `X_valid/valid_indices` keep the complete outer validation cohort. The existing A3
  temporary partition helper recognizes the populated fields and returns the same object.
  `prepare_split(..., full_level=True, thresholds=...)` remains a PreparedSplit-only
  adapter. For a single run, `prepare_run_split(..., full_level=True, thresholds=...)`
  prepares once and returns `(prepared, reference)` using the supplied run ID.
  Islam must explicitly adopt Full mode and remove inner regeneration from the production
  flow. PR #23's `split_builder is prepare_split` persistence condition must be updated
  when adopting the provenance entry point; wrapping the builder must not silently disable
  required artifacts. Verify outer AND inner positions, seed, target/positive definition,
  source provenance, run ID, and `artifact.dataset == experiment_record.dataset` before
  publication. Associate the existing PR #23 `split_artifact_ref` with both records. A2
  handles newly created empty directories after its artifact-write failure. A3 still owns
  rollback of later model/pipeline/record writes and dataset immutability during publication;
  the broader publication concerns are not completed by this A2-only change.
- **Kareem handoff:** `load_validation_rows(store, session_id, run_id)` still returns the
  exact full outer validation cohort for SHAP. New `load_effective_rows(...)` returns a
  dict keyed `train`, `calibration`, `selection`, `test` from verified saved positions,
  including all original columns. Historical outer-only v2 files retain SHAP recovery;
  four-partition recovery rejects absent inner membership rather than replaying a splitter.
  A4 must enforce non-null `split_artifact_ref`, cross-check run metadata/record identity
  and target definition, and fail closed for missing/corrupt required artifacts. Do not
  use legacy replay for Full runs. No A4 implementation was edited.
- **Scope / remaining dependencies:** No A1/A3/A4 implementation, shared schemas, workflow,
  dependency, model training, calibration, scoring, or preprocessing changes. Basic Level
  is deferred: the proposed predefined LR 80/20 train/test relative-ranking design and its
  thresholds/fallback behavior require A1/A3 product coordination. T-015 is still a stub.
  Fixed outer membership can remain infeasible for an inner group/time split or current
  minimums; this implementation intentionally rejects it without moving outer boundaries.
  T-016 remains IN_PROGRESS pending review and verified owner production adoption;
  exact-pinned backend CI must pass before merging the extension.
- **Verification:** Existing ignored `.venv`, Python 3.11.15 with pandas 3.0.2, numpy 2.4.4,
  scikit-learn 1.8.0; these are not the repository's exact direct pins. No dependency was
  installed/upgraded. Test storage used unique system-temporary directories; pytest cache
  and bytecode writes were disabled. From `backend`:

  ```powershell
  ..\.venv\Scripts\python.exe -B -m pytest tests/test_split_full.py tests/test_split.py tests/test_stub_contracts.py -q -p no:cacheprovider --basetemp $a2TestTemp
  ```

  Final hardening result: **178 passed** (93 Full cases and 85 existing A2/stub regressions),
  one existing pytest dependency deprecation warning. The original 56 Full cases were
  strengthened by 37 focused cases: independent frozen main-membership hashes, exact
  19/20 positive/negative and 4/5 group boundaries, odd validation sizes, unequal group
  sizes, and write-failure ownership/exception/artifact-preservation checks. Golden hashes
  cover ordered train/valid/test positions for the fixed fixture and seed 42 in each
  strategy, independently evaluated from main `0deec7a`, splitter blob
  `e231a5391dd4330590fd9c339732ae3c56198148`; tests do not depend on Git/network at runtime.
  Selected existing A3 regressions:

  ```powershell
  ..\.venv\Scripts\python.exe -B -m pytest `
    tests/test_ml_calibration.py::test_temporary_partition_accepts_a2_style_prepared_split_and_preserves_existing_partition `
    tests/test_ml_calibration.py::test_no_leakage_between_calibration_and_selection_sets `
    tests/test_ml_calibration.py::test_group_split_isolates_groups_across_train_cal_sel_test_and_preserves_indices `
    tests/test_ml_calibration.py::test_chronological_split_orders_train_cal_sel_test_strictly_and_preserves_indices `
    tests/test_ml_rf_and_sufficiency.py::test_sufficiency_gate_blocks_too_few_positives_in_each_part `
    tests/test_ml_rf_and_sufficiency.py::test_sufficiency_gate_blocks_too_few_negatives_in_each_part `
    tests/test_ml_rf_and_sufficiency.py::test_sufficiency_gate_blocks_too_few_groups_in_each_part `
    tests/test_ml_rf_and_sufficiency.py::test_random_forest_never_touches_test_split_during_training `
    -q -p no:cacheprovider --basetemp $a2TestTemp
  ```

  Result: **18 passed**, two existing dependency deprecation warnings. For every invocation,
  `$a2TestTemp` was a new path under `[System.IO.Path]::GetTempPath()` with a GUID suffix.
  Compatibility check: the same **93 Full tests passed** with unchanged PR #23 A3 modules
  (`ml/contracts.py`, `ml/storage.py`, `ml/train.py`, `schemas/experiment.py` at `6f18dce`)
  imported directly from Git into memory; all A2 code came from this branch. No A3 file
  was checked out or changed for that check. This verifies contract compatibility, not
  completed production adoption. Root `.venv\Scripts\python.exe -m ruff check backend scripts`,
  changed-file `ruff format --check`, and `git diff --check` passed.
  Full backend `pytest -q -p no:cacheprovider --basetemp $a2TestTemp` failed during collection:
  `tests/test_a4_scoring_and_explain.py:18`, `ModuleNotFoundError: No module named 'shap'`.
  XGBoost/TabPFN are also absent locally. No full-suite or exact-pin pass is claimed.
- **Submission / next step:** The teammate authorized one commit and an A2-only PR from
  `codex/a2-t016-full-level` to `main` after the seven-file scope and available checks pass.
  Preserve `azzahraa.dev` and the safety stash, use a normal feature-branch push, and do not
  approve/merge PR #23 or merge this PR. After submission, obtain review/CI and coordinate
  Islam/Kareem production adoption. No A3/A4 production-completion claim is made.

## A4 XGBoost scoring (T-027, Step 5.1-B)

- **Date / branch** 2026-12-06, `kareem.dev` at `54c28d9`.
- **Done** Added XGBoost v1.0 loading and relative scoring through the saved A3 pipeline.
  Verified exact score equality with direct inference across 183 leads using mixed,
  numeric-only, and categorical-only artifacts. The maximum absolute probability row-sum
  error measured in float64 was `2.9802322387695312e-08` against a tolerance of `1e-7`.
- **Verification** On Windows with base Python 3.13.3 and pinned XGBoost 3.2.0, focused
  tests passed (22), A4 passed (124), A3 XGBoost and evaluation passed (13), and the full
  backend suite had 500 passed, 1 xfailed (T-030), and 3 SHAP/Matplotlib warnings.
  `ruff check . ../scripts` and `pip check` passed. Ubuntu/Python 3.11 and cross-version
  joblib compatibility remain unverified.
- **Kareem's independent verification** Before the explanation guard, A4 had 124 passed and
  3 warnings, A3 XGBoost and evaluation had 13 passed, and the full backend had 500 passed,
  1 xfailed, and 3 warnings. Ruff, `pip check`, and `git diff --check` passed. Only the seven
  expected files were modified.
- **Files** `backend/app/scoring/{loader,score}.py`, `backend/tests/helpers/model_fixture.py`,
  `backend/tests/test_a4_scoring_and_explain.py`, `TASKS.md`, `CHANGELOG.md`, and this handoff.
- **Next step** Resolve the selected run before wiring default scoring. Coordinate A2 saved
  validation rows before XGBoost SHAP integration. T-027 remains `IN_PROGRESS`.

## A4 XGBoost explanation guard (T-025, Step 5.1-C)

- **Date / branch** 2026-12-07, `kareem.dev` at `54c28d9`.
- **Done** Both explanation entry points reject a loaded XGBoost run with `ValidationFailed`
  before split reconstruction. The new global and local cases verify zero calls to split
  reconstruction, pipeline transformation, and `LinearExplainer`.
- **Verification** On the same Windows base Python 3.13.3 environment, focused tests had
  2 passed and 3 warnings, A4 had 126 passed and 3 warnings, and the full backend had
  502 passed, 1 xfailed (T-030), and 3 SHAP/Matplotlib warnings. No failures.
  `ruff check . ../scripts` and `pip check` passed.
- **Files** `backend/app/explain/shap_explain.py`, `backend/tests/test_a4_scoring_and_explain.py`,
  `TASKS.md`, `CHANGELOG.md`, and this handoff.
- **Next step** The Step 5.1 changes are ready for manual commit. T-025 and T-027 remain
  `IN_PROGRESS`, with XGBoost SHAP and integration still pending.

## A4 selected-run resolver (T-025, T-027, Step 5.2-B)

- **Date / branch** 2026-12-07, `kareem.dev` at `4181b9c`.
- **Done** The shared loader resolves A3's published validation winner for implicit scoring
  and explanations while preserving explicit run IDs and the legacy singleton policy above.
  Production training tests covered LR and XGBoost winners, a newer unselected run of the
  opposite type, and replacement by a newly published cohort.
- **Verification** Windows base Python 3.13.3 with pinned XGBoost 3.2.0. Focused resolver
  tests had 47 passed, A4 had 171 passed, A3 training/evaluation/comparison had 43 passed,
  and the full backend had 547 passed, 1 xfailed (T-030), and 3 SHAP/Matplotlib warnings.
  The full suite gained 45 passing cases over Step 5.1. Ruff and `pip check` passed.
- **Files** `backend/app/scoring/loader.py`, `backend/tests/test_a4_scoring_and_explain.py`,
  `TASKS.md`, `CHANGELOG.md`, and this handoff.
- **Next step** The resolver is ready for manual review and commit. T-025 and T-027 remain
  `IN_PROGRESS`. The open integration work is listed above.

## A4 dual-basis selected-run compatibility (T-025, T-027, Step 6.1)

- **Branch** 2026-12-08, `kareem.dev` at `9a1a75f`.
- **Done** The strict v1 resolver accepts `validation` and `validation_selection` and still
  requires exact agreement with the selected experiment record. Regression tests cover both
  bases, both mismatch directions, and rejection of genuine calibrated winners at artifact load.
- **Verification** Windows base Python 3.13.3. Focused resolver 52 passed, dedicated A4
  181 passed, A3 regression 91 passed and 1 skipped, full backend 700 passed and 2 skipped
  with 3 existing warnings. Ruff, `pip check`, and Git diff checks passed.
- **Next step** Independent review of the loader, tests, and A4 notes before committing.
  Legacy split replay (Step 6.2) and calibrator consumption (Step 5.6) remain pending.

## A4 legacy LR split replay (T-025, T-027, Step 6.2)

- **Branch** 2026-12-08, `kareem.dev` at `ab91746`.
- **Done** Restored outer-only replay of eligible legacy stratified LR runs in the A4 loader.
  Historical row positions captured from `7a309e6` verify exact order in all three partitions,
  including a two-row validation set. Tested global and local SHAP and optional score factors
  from fitted artifacts with pre-calibration records.
- **Verification** Windows base Python 3.13.3. Focused replay 19 passed, dedicated A4 198
  passed, A2 split 79 passed, A3 regression 91 passed and 1 skipped, full backend 717 passed
  and 2 skipped with 3 existing warnings. Ruff, `pip check`, and Git diff checks passed.
- **Next step** Independent review before committing. Saved calibrator consumption, XGBoost
  SHAP, and authoritative persisted row recovery remain pending.

## A4 accelerated Batch B+C (T-025, T-027)

- **Branch** 2026-12-09, `kareem.dev` at `19b23d1`, with `origin/main` at `3740da8` integrated.
- **Done** Updated `scoring/loader.py`, `scoring/score.py`, and `explain/shap_explain.py` for shared
  saved calibration, Random Forest scoring, and exact tree factors. A4 tests use genuine A3 runs,
  including isotonic fits with the minimum row count lowered only in isolated fixtures.
- **Probe** Windows Python 3.13.3 and SHAP 0.51.0. Across 20 rows per saved artifact, weighted
  XGBoost's maximum encoded and grouped margin error was `9.54e-7`. Random Forest's maximum
  class-1 probability error was `2.89e-15` across numeric, categorical, and mixed inputs.
- **Verification** Post-merge A4 baseline 198 passed. Final A4 234 passed, focused A3 calibration
  48 passed and 1 skipped, and focused A3 RF, training, evaluation and comparison 75 passed.
  Full backend 790 passed and 2 skipped, with 3 existing SHAP warnings. Ruff and `pip check` passed.
- **Next step** Independently review Batch B+C before committing, then integrate Score and Explain
  across the API, tools, jobs and frontend. Historical tree explanations still require verified
  row recovery, and calibrated LR local explanations need separate base and calibrated scores.

## A4 Batch D integration (T-027, T-028)

- **Branch** 2026-12-09, `kareem.dev` at `5ac45eb` with `origin/main` at `3740da8` integrated.
- **Done** Connected the Score page and upload adapter to the public endpoint. The page shows the
  selected run, source data rows, score kinds, and base-model factors. Explicitly marked personal
  data is blocked even when a historical run still expects it.
- **Shared PR review** Kefah reviews `backend/app/api/v1/workflow.py` and the Score API tests.
  The route uses the existing bounded multipart reader and worker-thread dispatch to return
  `ScoringResult`. Nataly reviews `backend/app/tools/builtin.py`, which connects the existing
  `score_leads` entry to A4 with `llm_allowed=False`. `backend/tests/test_api.py` removes the
  obsolete Score stub case and `backend/tests/test_a4_score_api.py` covers the real route.
  AGENTS.md §§5 and 7 permit necessary, minimal cross-area work with PR disclosure and review.
- **Verification** Focused backend and OpenAPI checks passed 86 tests. Full backend passed
  807 tests with 2 skips and 3 existing warnings. Ruff, `pip check`, frontend lint, all 80 frontend
  tests, and the production build passed. The installed Vitest was 3.2.7. The lockfile pins 4.1.12.
  Headless Chrome scored 8 and 12 unlabeled leads against one real Logistic Regression training
  job on this working tree, with calibrated probabilities and factors visible on both uploads.
- **Open issue** Fast polling the existing training job on Windows can race the job record's
  atomic replace. The API smoke test waits for the real worker before reading its status.
- **Next step** T-027 and T-028 are ready for teammate review.

## A4 Batch E+F (T-025, T-026)

- **Branch** 2026-12-09, `kareem.dev` at `3e7a7e8` with `origin/main` at `3740da8`.
- **Done** Added validated historical SHAP, separate calibration semantics and global/local
  Explain views. LR supports eligible replay. Historical XGBoost and RF use verified v2 artifacts.
- **Shared PR review** Kefah reviews `backend/app/api/v1/workflow.py`, the additive Explain
  fields in `backend/app/schemas/workflow.py`, `docs/openapi.json`, the Explain API mocks and
  the affected API tests. Nataly reviews `backend/app/tools/builtin.py` and the registry test.
  Both tools are UI-only and the cloud field allowlist retains its existing scope.
- **Verification** Dedicated A4 and Score regressions 268 passed. Focused A2, A3, API, privacy
  and OpenAPI 224 passed and 1 skipped. Full backend 821 passed, 2 skipped and 3 existing SHAP
  warnings. Ruff, `pip check`, frontend lint, all 85 frontend tests, and build passed. Installed
  Vitest was 3.2.7 and the lockfile pins 4.1.12. Chrome exercised a production-trained calibrated
  LR run with 240 replayed validation rows. Separate API fixtures verified fitted LR, XGBoost
  and RF runs trained on the positions saved by A2.
- **Review follow-up** LR scoring factors now share Explain's validation recovery. The focused
  check passed 74 tests covering persisted backgrounds, legacy replay, damaged artifacts,
  Score API behavior, and factor bypasses. Ruff and Git diff checks passed.
- **Production dependency** A3 must publish the v2 split positions used by each tree run.
  TabPFN follows in a separate batch after synchronization with the merged A3 implementation.
- **At the PR #20 sync** Main at `3a60554` contained TabPFN v2 training. A4 Score and
  Explain integration followed in G1. Production v2 split publication was under review in PR #23.

## A4 Batch G1 (T-025 through T-028)

- **Branch** 2026-12-10, `kareem.dev` at `a8bc1c2` with PR #20 integrated and PR #23 outside
  this baseline. Windows Python 3.13.3 x64 used the isolated G0 environment with Torch
  `2.15.0+cpu`, TabPFN `10.3.0`, and an external `SKB_DATA_DIRECTORY`.
- **Checkpoint** The v2 classifier file is cached under
  `%LOCALAPPDATA%/Sieve/checkpoints/tabpfn-v2` and is 29,009,539 bytes. SHA-256
  `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49`.
  [Prior Labs checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt)
- **Scoring** The A4 loader checks the published run, v2 checkpoint and limits metadata,
  fitted estimator and device, and feature and class contracts. Score uses the saved
  preprocessing, positive-class probabilities and run-bound calibration, if present.
  Score reports unavailable factors for TabPFN. Explain returns `EXPLANATION_UNAVAILABLE`
  before loading model binaries or recovering historical rows.
- **Real CPU probe** A 48-row training partition took 0.38 s to fit, 2.80 s to score validation,
  and 0.53 s to serialize. The model artifact was 29,118,711 bytes. A fresh process with
  blocked networking and an empty cache loaded the model in 0.21 s after imports,
  scored eight rows in 2.59 s, and matched the original predictions exactly. Repeating eight
  rows gave identical results. Single-row versus batch inference differed by at most
  `2.61e-7`. Fitted context can retain training data and remains session-local.
- **Public workflow** The default gate accepted 560 synthetic rows (336 train, 56 calibration,
  56 selection, 112 test). All four candidates finished in 39.1 s. TabPFN won with selection
  PR-AUC 0.89548 and selected Platt calibration. Three multipart Score requests (8, 5, and 8
  rows) succeeded with an empty checkpoint cache. The repeated submission returned the same
  response. Chrome against the production build ranked both uploads and showed estimated
  probabilities, TabPFN attribution, and the factor availability finding.
- **CPU limits** A probe evaluated 512 leads in one prediction and in 128-row chunks in
  separate processes. The ranking matched and the maximum score difference was
  `5.75e-7`. Chunks were slower (54.1 s versus 47.7 s) and reached 466 MiB peak working set
  versus 456 MiB for one call. G1 keeps TabPFN's automatic memory handling. Latency and memory
  at larger upload sizes remain unverified. CUDA and MPS artifacts require their saved runtime.
- **Verification** The full empty-cache backend run passed 847 tests with 8 skips and 7 warnings.
  It included 283 dedicated A4 passes with 4 checkpoint-gated skips, 11 weights-free A3 TabPFN
  passes, and both OpenAPI tests. With the verified checkpoint, all 16 G1 tests and all 13 A3
  TabPFN tests passed across the focused run and one isolated retry after a subprocess timeout.
  Ruff, `pip check`, frontend lint, all 86 Vitest tests, and the production build passed.
  Installed Vitest was 3.2.7 and the lockfile pins 4.1.12.
- **Next step** G2 starts with an offline TabPFN-specific explanation runtime and parity
  probe against the saved artifact. Historical explanations need trustworthy persisted
  validation provenance. PR #23 production split publication was pending at the G1 baseline.

## A4 Batch G1.5-A synchronization

- **Current status** Incoming main at `9923612` includes PR #21's Dashboard updates and PR #23's
  production v2 split persistence. Earlier PR #23 review and pending notes describe their
  original baselines.
- **Next step** G1.5-B will adopt the persisted split references in A4 and update the
  affected production-training test expectations.

## A4 Batch G1.5-B production split provenance

- **Baseline** `kareem.dev` at `1bae161` includes PR #21 and PR #23 from main `9923612`.
- **Resolution** A4 checks canonical split references across the published winner, metadata,
  and experiment record. Explicit loads still bypass evaluation selection and validate both
  run records. Implicit legacy selection rejects unpublished marked runs.
- **History** Marked runs require a verified v2 split. Explain uses the full ordered outer
  validation partition, covering calibration and selection. Eligible markerless LR replay
  remains available when the split file is absent. Failed LR recovery suppresses optional
  factors while preserving valid scores, calibration, rank, and duplicate rows. Tree and
  TabPFN Score use their fitted artifacts without historical row recovery.
- **Verification** Focused resolver and production API tests passed 69 cases. The full
  weights-free run passed 874 tests with 9 skips and 4 warnings, including 299 dedicated A4
  passes, 11 split-wiring passes, and both OpenAPI checks. Ruff and `pip check` passed.
  Frontend lint and build passed, and the isolated frontend rerun passed all 93 tests,
  including the Dashboard regressions. Three Setup cases failed while the initial run
  overlapped backend tests. Installed Vitest is 3.2.7 and the lockfile pins 4.1.12.
- **TabPFN verification** The sequential checkpoint-enabled A4 and A3 run passed all 30
  tests. The default-gated 560-row production fixture requested TabPFN as its only candidate.
  The trainer selected Platt calibration. Public Score matched the saved estimator and
  calibrator with an empty checkpoint cache, and both Explain endpoints reported unavailable.
- **Browser** Chrome verified the production Explain page for a Platt-calibrated LR run.
  It displayed the global chart over 240 saved validation rows and signed contributions
  for row 1 with the estimated probability shown separately.
- **Follow-ups** A2 Full Level validation partition persistence and final preprocessing still
  need integration. PR #23's exceptional publication and cleanup cases remain MVP hardening
  follow-ups. G2 will evaluate TabPFN attribution separately. Until then, its historical
  Explain endpoints return `EXPLANATION_UNAVAILABLE`.

## Previous A4 session - H5-A synchronization

- **Merge review** `kareem.dev` at `c789104` includes the pending merge of `9faca2a` with PRs
  #24 (export findings), #27 (training publication rollback) and #22 (Groq agent).
- **A4 contract** The multipart Score and Global/Local Explain handlers retain
  `llm_allowed=False`. Marked historical runs recover the ordered outer validation rows from
  `split.json`. Eligible markerless LR replay still uses the frozen legacy rules. TabPFN Score
  uses saved calibration when present and TabPFN Explain reports unavailable.
- **Focused verification** Backend 232 passed and 16 skipped, including 11 LangGraph cases
  and five checkpoint-gated TabPFN cases. The live OpenAPI contract matched the checked-in
  schema. Ruff, pip check, frontend lint and 30 focused frontend tests passed. The frontend
  used installed Vitest 3.2.7 against lockfile 4.1.12. Full-suite verification remains pending.
- **Next step** Coordinate ownership of the markerless LR replay adapter with A3 in H5-B before
  removing it from `app.ml.contracts`. Keep the exact legacy replay behavior while validating
  the eventual T-015 and T-016 Full artifact contracts separately.

## Previous A4 session - consumer foundations before PR #34

- **Baseline** `kareem.dev` at `0700124`, with main `6edd56e` pending as a merge. PR #35
  supplies active saved-cohort EDA, config invalidation, and its status-aware UI. Its EDA
  registry entry and the three UI-only A4 tools coexist.
- **T-015** Isolated consumer tests use the released fitted description and policy for
  LR, XGBoost, RF and native TabPFN inputs. Inference uses one transform for scores and
  diagnostics. SHAP uses the validated dense representation and existing attribution units.
  Production loading still uses the established ColumnTransformer contract.
- **T-016** Historical validation reads one verified split snapshot and reconciles Full
  label semantics and effective class counts with the fitted run. Explain retains the
  exact outer validation order. Historical outer-only v2 and eligible markerless LR
  replay are supported. A future authoritative run marker can require Full membership.
- **T-048** Score and both Explain tool handlers acquire the existing process-wide lock
  once inside the API's worker execution. The planner still excludes these tools.
- **Verification** Focused backend 226 passed and 6 skipped, including five local
  TabPFN checkpoint cases and one compiled LangGraph case. PR #35's active-cohort
  regression and the combined live OpenAPI contract passed. Ruff and pip check passed.
- **H5-F** Reconcile A3's final preprocessing identity, stored policy and fitted lineage,
  representation and TabPFN indices/fit mode. Connect the agreed Full discriminator to
  historical validation, verify ordered producer publication and PR #35's EDA cohort, and
  confirm both historical LR families and serialized import paths after helper relocation.
  Test authorized production loaders and native TabPFN offline reload before enabling the
  new path. TabPFN Explain and factors remain unavailable pending its separate work.

## Spike notes

These notes record the original PR #20 implementation and verification. The Batch E+F
handoff above records current A4 behavior during the sync.

### T-024: TabPFN v2 core model integration (2026-12-08, D9)
- **Decision (D9):** TabPFN is a core model alongside Logistic Regression, Random Forest, and XGBoost (per Dr. Murad's review, 2026-12-08). Code explicitly pins `ModelVersion.V2` (`Prior-Labs/TabPFN-v2-clf`, `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, 27.7 MiB, ungated, no PriorLabs login/token) so the library default (`v3.5`, non-commercial, gated login, 835.4 MiB) is never used accidentally.
- **Versions & Python support:** `tabpfn==10.3.0` (requires Python `>=3.10`, verified on Python `3.12.3` local and `3.11` CI) with CPU-only `torch==2.15.0+cpu` (~199.8 MiB wheel vs ~3.0+ GiB Linux CUDA PyTorch; CI `.github/workflows/ci.yml` pre-installs CPU-only PyTorch before `requirements-dev.txt`).
- **Licenses & attribution (verified 2026-12-08; Section 10 copy added 2026-12-09):**
  - Package (`tabpfn==10.3.0`): **Apache-2.0** (`https://github.com/PriorLabs/TabPFN/blob/main/LICENSE`).
  - Model weights (`ModelVersion.V2`): **Prior Labs License v1.1** (Apache 2.0 + Section 10 attribution: prominently display `"Built with PriorLabs-TabPFN"` in UI/docs and include a copy of the license text; allows academic and commercial use; source: `https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt`, canonical URL: `http://priorlabs.ai/tabpfn-license`).
  - Compliance locations: prominent `"Built with PriorLabs-TabPFN"` attribution and license links appear on the Models page (`frontend/src/pages/Models/ModelsPage.jsx`), in `README.md`, in `ExperimentRecord.model_license`, in `backend/app/ml/tabpfn_support.py`, and in `THIRD_PARTY_NOTICES.md` (which includes the verbatim full text of Prior Labs License v1.1).
  - Rejected weights: `TabPFN-3.5` (835.4 MiB) and `TabPFN-3.5-Fast` (318.7 MiB) use `TABPFN-3.5 License v1.0` (non-commercial & non-production; gated browser login / `TABPFN_TOKEN`; source: `https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE`, `https://docs.priorlabs.ai/models#tabpfn-model-license`) and risk OOM on 3.4 GiB RAM.
- **Real TabPFN v2 limits (`tabpfn.inference_config`):** `1,000` training rows on CPU (`MAX_CPU_SAMPLES`, never overridden: `ignore_pretraining_limits=False`), `10,000` training rows on GPU, `500` features (checked on both raw and one-hot encoded matrices), `10` classes (Sieve is binary = 2).
- **CPU row-limit vs. default sufficiency-gate interaction (limitation & feasible demo envelope):**
  - With Sieve's 60/10/10/20 split (`train` / `calibration` / `selection` / `test`) and the default T-047 sufficiency gate (`min_split_class_count = 20` positives and `20` negatives in every partition), the 10% `calibration` and `selection` splits require `0.10 * N * p >= 20` (`N >= 200 / p`) and `0.10 * N * (1 - p) >= 20` (`N >= 200 / (1 - p)`).
  - At a ~10% positive rate (`p = 0.10`), passing the default sufficiency gate requires `N >= 2,000` rows, which yields `1,200` training rows (`> 1,000` CPU limit). Because Sieve never overrides `MAX_CPU_SAMPLES`, **TabPFN v2 is always skipped on CPU for ~10%-positive datasets under the default sufficiency gate** (LR, RF, and XGBoost still train normally; on a CUDA GPU, TabPFN v2 supports up to `10,000` train rows / `~16,666` total rows).
  - **Feasible CPU demo configuration (under default `min_split_class_count = 20`):** total rows `N <= 1,666` (`train <= 1,000`) and positive rate `~12.01% <= p <= ~87.99%` (verified via `temporary_prepare_split` + `check_split_sufficiency(..., thresholds=get_thresholds())` + `check_tabpfn_limits(..., device="cpu")`: `N = 2,000, p = 10%` -> `1200/200/200/400` skipped on CPU; `N = 1,666, p = 12.5%` -> `999/166/167/334` with `20`/`21` cal/sel positives passes both; `N = 1,600, p = 15%` -> `960/160/160/320` with `24` cal/sel positives passes both; `N = 1,000, p = 25%` -> `600/100/100/200` with `25` cal/sel positives passes both; `N = 800, p = 30%` -> `480/80/80/160` with `24` cal/sel positives passes both).
- **Machine measured on:** Ubuntu Linux, Python `3.12.3`, `Intel(R) Core(TM) i5-3230M @ 2.60GHz` (2C/4T, no GPU), `3.4 GiB` RAM + `4.5 GiB` swap, CPU-only single process (`device="cpu"`, `n_estimators="auto"`, `random_state=42`, `torch.manual_seed(42)`).
- **Measured CPU latency & memory (real `ModelVersion.V2` weights):**
  | Dataset | Split (train/cal/sel/test) | Features (raw/enc) | Train pos rate | `fit` (s) | `predict_proba` sel (s) | `predict_proba` cal (s) | Peak RSS (MiB) | Notes |
  |---|---|---|---|---|---|---|---|---|
  | `clean_leads.csv` (300 rows) | 180 / 30 / 30 / 60 | 7 / 23 | 32.2% | 1.174 | 33.309 | 37.994 | 517.0 | `classes_=[0, 1]`; 2-run determinism `max_diff=0.0` (exact); `joblib` round-trip 28.16 MiB in 0.428s (`reload_diff=0.0`) |
  | `synthetic_10pct_500` (500 rows) | 300 / 50 / 50 / 100 | 5 / 11 | 10.0% | 0.773 | 40.331 | 36.935 | 606.0 | `sel_pr_auc=1.0000`, `sel_brier=0.0154` (direct run without default gate) |
  | `synthetic_10pct_1000` (1000 rows) | 600 / 100 / 100 / 200 | 5 / 11 | 10.0% | 0.493 | 112.308 | 87.174 | 606.0 | `sel_pr_auc=0.8281`, `sel_brier=0.0336` (direct run without default gate) |
  | `demo_30pct_800` (800 rows, **default gate passed**) | 480 / 80 / 80 / 160 (pos: 144/24/24/48, neg: 336/56/56/112) | 5 / 11 | 30.0% | 1.437 | 60.296 | included in job wall time | 567.1 | End-to-end `train_models_job` with default `get_thresholds()` (`min_split_class_count=20`, `enforce_sufficiency_gate=True`) and all 4 core models: total wall time `181.091s`; LR (`fit=0.109s`, `infer=0.007s`, `sel_pr_auc=0.9318`, `platt`), RF (`fit=1.563s`, `infer=0.085s`, `sel_pr_auc=0.9091`, `platt`), XGB (`fit=0.249s`, `infer=0.008s`, `sel_pr_auc=0.8874`, `uncalibrated`), TabPFN (`sel_pr_auc=0.9367`, `uncalibrated`, **selected winner**, `test_evaluation_count=1`) |
- **Saved artifact reload, checkpoint-cache independence, and GPU-to-CPU portability:**
  - Verified in a fresh Python subprocess (`test_real_tabpfn_v2_subprocess_reload_without_cache_or_network` in `backend/tests/test_ml_tabpfn.py`) with network sockets hard-blocked (`HF_HUB_OFFLINE=1`, `socket.socket` raising), `TABPFN_MODEL_CACHE_DIR` / `XDG_CACHE_HOME` / `HOME` pointing to empty directories, and the ephemeral training checkpoint file deleted prior to reload: `joblib.load("model.joblib")` (`27.77 MiB`, `load=10.52s`) followed by `predict_proba` (`2.46s` on 4 rows) **without refit** succeeded (`exit=0`, `orig_model_path_exists=False`, `max_abs_diff=0.0` vs. in-process).
  - **Original checkpoint cache is NOT required at inference/scoring time** because standard `joblib.dump` serializes the full fitted `TabPFNClassifier` including embedded PyTorch weights and in-context executor state into `model.joblib`.
  - **GPU-to-CPU portability limitation:** Because Sieve persists every model via standard `joblib.dump` (`schema_version = 1`), PyTorch tensors inside `model.joblib` retain their training device. A `TabPFNClassifier` artifact trained on a **CUDA GPU** cannot be directly unpickled with `joblib.load` on a **CPU-only** machine (PyTorch raises `RuntimeError: Attempting to deserialize object on a CUDA device...`). CPU-to-CPU loading is verified; GPU-to-CPU portability would require moving tensors to CPU before saving or adopting `tabpfn`'s `.tabpfn_fit` (`save_fit_state`/`load_from_fit_state`, which moves tensors to CPU but omits base weights and therefore requires the checkpoint cache at load time) in a future schema revision.
- **Temporary preprocessing choice (to revisit with A2 after T-015):**
  - Passing `tabpfn` through the shared unscaled median-imputation + constant-imputation + one-hot encoding pipeline (`temporary_build_preprocessor("tabpfn", ...)` in `backend/app/ml/contracts.py`) is a **temporary methodological choice** to keep all four core models behind one uniform `schema_version = 1` contract until A2 merges `T-015` (`backend/app/data/preprocess.py`).
  - Because TabPFN v2 natively handles missing values and categorical columns—and one-hot expansion can inflate feature counts toward the 500-feature cap—TabPFN-specific preprocessing should be revisited jointly with A2 once `T-015` lands.
- **CPU vs GPU & imbalance honesty:** A GPU is strongly recommended for faster inference (on this 2012 dual-core CPU, predicting 100 rows against 600 training rows takes ~1.5–2 min per call because TabPFN evaluates in-context attention at predict time). `TabPFNClassifier` has no `class_weight` parameter; `ExperimentRecord.class_imbalance` records `strategy="none_unsupported"` with a warning note, and shared post-hoc calibration runs on the held-out calibration split.
- **Skip behavior & weights-free CI:** Whenever `tabpfn` is not installed, local v2 weights are not cached (`~/.cache/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` or `TABPFN_MODEL_CACHE_DIR`), dataset dimensions exceed v2/CPU limits (>1,000 train rows on CPU, >10,000 on GPU, >500 raw or encoded features, >10 classes), or an OOM/runtime error occurs, TabPFN is skipped cleanly with a clear user-safe reason recorded in `ExperimentRecord.skipped_models`, `evaluation.json`, and the Models page while all other core models still train. CI never downloads weights and skips the guarded real-model tests when weights are absent.

## Open questions
- Resolved 2026-12-09: Ollama Cloud has no free usage, so the team switched to Groq's free tier (`qwen/qwen3.8-27b`). Still open: Groq data-retention terms.
- `TBD(reviewers)`: reviewers per area (area roles are in `TASKS.md`).
- `TBD(threshold values)`: confirm or change the defaults in BRD §8.
- LeadForge license: the dataset card says MIT; confirm for the version downloaded (T-041).
- Should the old `Sieve_SYSTEM_PROMPT_v0.md` be retired or updated? It still says the LLM is
  local and puts the docs in the repo root, which conflicts with AGENTS.md.
- Should AGENTS.md §1 say that §3 product rules change only through a BRD change, not through a
  chat instruction? Currently "current teammate instruction" ranks above everything.
- Should the LLM receive local explanations or lead rankings at all (a single lead's feature
  values are effectively a raw row)? Decide in T-030.

## Notes for the next developer or AI tool
- Read `AGENTS.md` first. Work on your own `<firstname>.dev` branch.
- Routers stay thin: check the session, then `registry.dispatch(tool, input, ctx)`.
- To implement a stub: write the service function, wire it in `app/tools/builtin.py`, remove the
  `xfail` marker of its contract test, update the mock in `frontend/src/api/mocks/` if the schema
  changed, regenerate `docs/openapi.json`.
