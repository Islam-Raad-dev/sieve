# PROJECT_CONTEXT.md: current state and handoff

## Current status

2026-12-16 final A2 handoff: PR #41 now includes inactive injected-client preparation
and exact-reference analysis UI, synthetic offline workflow/HTML export and an explicit
A5 cloud acceptance gate. PR #40 provides provisional read-only Full snapshot handoff;
no production lifecycle/policy is activated. Fresh evidence: native backend 1799/16,
frontend 126; conditional combined backend 2226/21. Manual A5 gate: 3 failed/1 passed,
a release blocker for A5 adoption, not part of passing unit counts. T-017/T-018 remain
IN_PROGRESS. See A2_SUBMISSION_READINESS.md for exact boundaries and owner decisions.

### Previous submission-audit status (2026-12-16; preserved)

2026-12-16 submission audit on current main `ef07fa8`: A2 preprocessing/Full splitting,
identity and saved-run recovery are merged (PR #25/#26/#38/#39); actual A3 training adopts
them. T-015/T-016 acceptance is verified; T-017/T-018 retain the production blockers in
[A2_SUBMISSION_READINESS.md](A2_SUBMISSION_READINESS.md). New A2-only page hardening and
real API workflow tests are isolated on `codex/a2-submission-readiness`, not the preserved
multi-owner prototype. PR #40 is green, conflict-free and Ready for Review; Islam requested.
No PR was approved/merged. No production disclosure or pre-training lifecycle was assumed.

### Previous current-status snapshot (2026-12-15; preserved)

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

The deterministic Python services implement local scoring and explanations for saved
Logistic Regression v1.0 runs with `relative` scores. API, tool and agent wiring, background
jobs, and Explain and Score page integration are pending.

### Supported artifacts and validation

- The loader supports `RunMetadata` and `ExperimentRecord` schema version 1 and the fitted
  temporary `ColumnTransformer` layout. Numeric columns use median imputation and scaling.
  Categorical columns use string conversion, constant imputation, and one-hot encoding
  with unknown categories ignored by the encoder.
- Before loading binaries, the loader checks model version, run identity, ordered input schema,
  score type, seed, and consistency of the saved target and positive label. It checks fitted
  class order `[0, 1]`, feature dimensions, and the ordered transformed feature names and groups
  against the fitted pipeline. Joblib binaries must come from trusted training storage.
- Split reconstruction checks the saved dataset's SHA-256 fingerprint, split strategy, and class
  balance. Exact original row identity requires persisted indices or stable row references.

### Scoring

- New leads must supply the saved model's required input columns. The service uses the fitted
  pipeline in transform-only mode. Invalid numeric text and infinities are rejected.
  Supported missing values pass to the fitted imputer. Extra columns are ignored and reported
  as `EXTRA_COLUMN` (INFO). Unseen categories produce `UNSEEN_CATEGORY` (WARNING).
  Columns with more than 50% missing values produce `HIGH_MISSING` (WARNING).
- The service validates transformed dimensions and binary prediction shape, finiteness,
  range, and row sums. It returns raw class-1 model outputs labeled `relative_score` and sorts
  them in descending order. Exact ties use the original input position. Distinct near-equal
  scores retain raw-score ordering, and duplicate leads retain their own positions and ranks.
- By default, the service attempts factors for the top 20 ranked leads, with up to three
  factors per lead. It selects signed grouped contributions by absolute magnitude, with
  feature name as the tie-breaker, and includes only magnitudes above `1e-9`.
  Factor failures preserve the ranking, return `TOP_FACTORS_UNAVAILABLE` (INFO), and log a
  fixed message without exception details.

### Explainability and errors

- Global importance is the mean absolute grouped SHAP contribution. Encoding-level
  contributions are summed back to their original input feature, and local contributions retain
  their signs. The LR base value and contributions are in log-odds. The local score is the
  uncalibrated raw class-1 model output.
- Standalone global and local explanations use reconstructed validation data. The local
  `row_index` is a zero-based position within that validation set. Scoring factors explain new
  leads using the same validation background. The service samples up to 100 background rows
  and 500 global explanation rows using the saved seed. The global plot and local contribution
  list each show up to 10 features. Both public explanations include `CAUSAL_DISCLAIMER`.
- The runtime checks SHAP dimensions, finite contributions, a finite scalar base value, and
  preservation of each row's contribution sum after grouping. Regression tests separately
  verify that the base value plus the complete grouped sum before truncation matches
  `decision_function` within `atol=1e-6` and `rtol=0`.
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

- A2/A3 need persisted split indices or stable row references tied to the dataset fingerprint
  and training run, historical split configuration for group and time split integration, and
  compatibility with the final preprocessing and feature metadata contracts.
- A3 needs XGBoost and TreeExplainer integration, a calibration artifact and inference
  contract, and an agreed selected-model source to replace the temporary latest-run assumption.
- Shared response schemas need explicit SHAP units and row-reference semantics. A5/A6 need
  safe tool, API, job, and agent wiring. A4 needs Explain and Score page integration and tests.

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

## Spike notes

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
