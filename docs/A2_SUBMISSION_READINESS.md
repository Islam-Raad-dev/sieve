# A2 submission verification — 2026-12-16

This is a verified handoff, not approval of the preserved integration prototype.
Task statuses live in TASKS.md; requirements/thresholds remain in BRD FR-008/009/010,
AC-012 and section 8. Latest fetched main: `ef07fa85e5b1737f434d876fc3ace9f149272f49`.

## Acceptance audit

| Task | Verified evidence | Remaining limitation |
|---|---|---|
| T-015 | Four preprocessing profiles; train-only fit, serialization, lineage and real LR/RF/XGBoost regressions. New real API tests inspect persisted train medians/scaler sample counts, inference without refit and repeatability. | Real TabPFN weights are unavailable; optional model tests remain skipped. Dense-output byte estimates do not bound peak process memory. A4's legacy loader is a separate adoption dependency. |
| T-016 | Native Full stratified/group/chronological splits, configured sufficiency, all-pair isolation, tied times, duplicate rejection, source-bound saved positions and historical readers. New real API tests use existing defaults and exact Train/outer Valid/Cal/Selection/Test recovery. | Membership materializer PR #40 needs independent review; no authority/lifecycle is added by it. |
| T-017 | Deterministic core/charts, explicit approved roles/disclosure, saved-run recovery and identities are merged in PR #38/#39. Actual application EDA recovers the selected run's Train rows. Synthetic-policy internal charts pass Plotly validation. | Production GET EDA is post-training and intentionally suppresses all charts. Pre-training lock/identity adoption and production disclosure approval are absent. FR-008 cannot be claimed fully delivered. |
| T-018 | Page renders released figures/rate and loading/empty/error/retry states. New tests hide unreleased charts/insights, retain honest zero/unavailable values, escape text and reject stale session responses. | Browser acceptance with a real available-policy EDA response depends on A6's approved adapter/policy. Mock charts are not evidence of production EDA. |

## Verification and what it proves

`backend/tests/test_a2_submission_workflow.py` exercises real FastAPI upload -> saved
setup -> quality/warning acknowledgement -> background LR training -> persisted Full
artifact -> verified Train identity -> internal EDA -> real Plotly validation for all
three strategies. It uses the unchanged configured training thresholds, no model or
statistical mocks, and no invented cohort/run identity. It trains twice and compares
membership and transformed values; held-out inference cannot refit. PII is excluded.
Dataset mutation is rejected even when it changes only a held-out row.

The test deliberately keeps the public API suppressed and checks its actual HTTP 422
before training. It does **not** demonstrate pre-training locking. `load_validation_rows`
is the A2/A4 recovery boundary verified here; it is not A4's production model loader.

Frontend tests exercise the API abstraction and page rendering; only the Plotly wrapper
is mocked there. Backend tests construct real Plotly figures. Lint/build pass separately.
Removed the old optional Git-object PR #25 harness and in-memory A3 metadata patch in
`test_preprocess_integration.py`; its native-reader/real LR/RF/XGBoost checks now run
against actual merged modules (6 passed, 1 uncached-TabPFN skip). No Git-history skip can
hide Full-reader regressions in a shallow checkout.
Read-only compatibility run with PR #40's actual module and byte-identical 98 tests plus
new workflow/A3/API checks: 309 passed, 1 Windows symlink skip. An initial cross-checkout
pytest conftest-name collision was fixed in the temporary harness; no assertion was
weakened. This compatibility run is distinct from adopting #40 into main.
No new dependency or version changes were made; the existing frontend dependencies
were reused only after package.json/package-lock.json hashes matched. Python 3.11's
17 direct pins match. Final counts are recorded in PROJECT_CONTEXT's Last session.

## Concrete downstream blocker (outside A2)

A fresh actual `train_models_job` LR run on the synthetic fixture writes
`model_version=1.0`, `preprocessing_version=a2_t015-v1`, `score_type=calibrated`.
Calling the actual A4 `app.scoring.loader.load_run()` rejects it at
`backend/app/scoring/loader.py:118` with `SessionCorrupted: This saved score type is unsupported.`
The same loader also requires an old ColumnTransformer layout (line 216) and replays
`temporary_prepare_split` (line 298). `app/scoring/score.py:145` cannot apply calibrated
runs. Do not bypass these checks or present a hand-built RunBundle as production
integration evidence. Kareem/Islam must adopt the saved pipeline/metadata/calibrator
contract and authoritative saved outer Valid rows. Current score upload is still a 501
stub at `backend/app/api/v1/workflow.py:132`; A4/A6 own publication of that route.
Open PR #37 (`kareem.dev`, inspected head `a96c5b4`) already contains version-aware T-015
loading, calibrator application and saved validation snapshot recovery. Review/integrate
that existing work rather than implementing a competing A2 fix.

A conditional isolated integration was verified against exact heads: main `ef07fa8`,
PR #37 `a96c5b48ba16e6f20cab5e98af0f97e447cc959a`, PR #40
`e9d1c967df358aca7050fa506aa7a6bd86f1d42b`, and this candidate's unchanged A2 code/tests.
The combined full backend passed **2101 tests, 21 skipped, no failures**; frontend
**110 passed**, lint and build passed. Both checkouts passed their own OpenAPI parity tests;
PR #37's legitimate API/schema changes occur only in the compatibility checkout, not here.
The suite includes actual production train -> score -> persisted-history SHAP workflows
for LR/stratified, XGBoost/group and RF/chronological, not only hand-built RunBundle tests.
No real uncached TabPFN execution is claimed (8 weight-dependent tests skipped in this
combined suite, plus 11 optional LangGraph, one UCI dataset and one symlink test).

This is **conditional compatibility**, not an approved merge: GitHub reports PR #37 as
conflicted with Islam's Changes Requested review. A local three-way preview conflicted
in CHANGELOG.md, docs/PROJECT_CONTEXT.md and backend/app/data/split_artifacts.py. The
test-only resolution keeps main's `_load_validated_snapshot`, all Full/frame/byte checks
and defensive Train recovery; A4's additive `load_validation_snapshot` calls that same
helper. Both documentation histories are retained. The A4 helper returns the verified
artifact and exact ordered outer Valid copy without introducing a second loader.
Kareem/Islam must resolve/review the published branch and rerun verification. None of
those A4/schema/reader reconciliations or PR #40's implementation/tests are in this PR.
The isolated checkout is `C:/Users/User/.codex/worktrees/a2-submission-pr37-check/sieve`;
it is a detached test experiment, not a deployment or a publication branch.

## Decisions to approve today — proposals only

Islam (A3) / Kefah (A6):

1. Full-only pre-training preparation, default seed 42; reuse the existing proportions
   and BRD section 8 thresholds unchanged. No new global 1000-row gate.
2. Proposed explicit production tags: `sieve-binary-labels-v1` and
   `t016-full-sufficiency-v1`; confirm that they represent the existing validated label
   matcher and effective saved policy. The saved algorithm remains `t016-v1`.
3. Approve/amend the existing **unmerged prototype**: immutable revisioned
   `cohorts/<revision>-<identity_sha256>/manifest.json`, complete source/membership
   checks, then atomic activation of the exact manifest reference. This is ordered
   publication, not a transaction; orphaned inactive manifests must not be auto-activated.
   A6's single-process lock cannot support multiple backend workers.
4. Explicit prepare/lock action (`POST /cohort/lock` in the prototype), with status GET.
   GET EDA never creates membership. Changed cohort policy/dataset invalidates cohort;
   changed EDA roles/options/disclosure invalidates EDA only. A3 consumes the saved
   partitions, checks identity/revision/config before publication and never silently
   falls back to a new split. Restart/stale/missing/corrupt cases fail closed.
5. Real-upload disclosure stays **None/suppressed** until an operator policy and A5
   cloud projection are approved. Repeated-query/cohort differencing needs a workflow
   restriction; minimum cell counts alone do not solve it.

Synthetic verification only uses semantic tag `demo-synthetic-binary-v1`, sufficiency tag
`demo-synthetic-full-v1`, computation tag `demo-eda-v1`, and DisclosurePolicy(min_cell_count=5).
The current disclosure identity schema remains version **1** plus its computed SHA-256;
no new policy schema/version is invented. Recommended demo-only EdaOptions are exactly:

```json
{"histogram_bins":5,"top_categories":5,"max_rows":1000,"max_features":5,
 "max_input_cells":10000,"max_categories":20,"max_correlation_pairs":3,
 "max_charts":30,"max_output_bytes":250000,"max_label_chars":64,
 "disclosure":{"min_cell_count":5}}
```

These are synthetic-test operational limits, not production defaults, a universal
privacy guarantee or a bound on peak process memory. Current main has no production
EDA policy configuration interface; setting prototype environment variables on main
will not enable it. Do not weaken main's fail-closed service for a demo.

## Exact ownership and smallest next integration

The preserved `a2-cohort-integration` checkout is detached at `6edd56e` and contains
multi-owner uncommitted code predating merged identity canonicalization. It is evidence
and a prototype, not a module set to copy wholesale onto main. Both stashes and backups
remain intact. Inspect/reconcile each owner change against current main before adoption.

| Owner | Files/contracts requiring agreement/adoption |
|---|---|
| A2 | PR #40 `data/split_prepared.py` materializer; prototype `data/split_cohort.py`, `SplitArtifactContent` extraction in `data/split_artifacts.py` and `_bind_full_snapshot` extraction in `data/split_identity_adapter.py` require the agreed lifecycle contract first. Preserve PR #39 canonicalization when reconciling. No competing splitter. |
| A3 — Islam | `backend/app/ml/train.py`: consume verified active PreparedSplit and saved result, recheck revision/config/identity before run publication, retain per-run split.json and class/metadata consistency. Retain train-only preprocessing and cal/selection/test separation. |
| A6 — Kefah | `backend/app/core/{cohorts,session_store}.py`, `backend/app/config/settings.py`, `backend/app/api/v1/workflow.py`, `backend/app/data/eda.py`, `backend/app/schemas/workflow.py`, `backend/app/tools/builtin.py`, `frontend/src/api/{client,mocks/index}.js`, generated OpenAPI: approve lifecycle/atomic publication, explicit policy/versions, approved role/semantic mapping, bounded canonical core response, errors and public provenance. |
| A2/A6 | After those endpoints exist, EdaPage's prepare/poll/lock controls and actual available-response browser acceptance can be added; do not advertise unavailable controls now. |
| A5 — Nataly | `backend/app/agent/llm_input.py` and tool exposure: allowlisted cloud-safe aggregates only, consistent suppressed/unavailable treatment, no raw rows/PII/config/membership/job details; constrain repeated queries. |
| A4 — Kareem with Islam | `backend/app/scoring/{loader,score}.py`, explanation/history and SHAP loaders: accept current fitted version/lineage, apply calibrators correctly and consume saved membership without replay. |

After approval, jointly run pre-training lock -> EDA -> training with splitting forbidden
on restoration; compare exact saved membership and identity across EDA and every run.
Cover source/config/policy mutation, EDA-only changes, stale revision, failed publication,
restart, concurrent config change, missing/corrupt manifests, PII/withheld cloud output,
A4 calibrator application, historical runs and real browser states. Run existing full
backend/frontend suites and OpenAPI parity. Only then mark T-017/T-018 COMPLETED.

## Prepared acceptance gates for the next integration slice

These gates use existing test sources in the preserved prototype; they do not approve
its interfaces or install them into main. Do not copy its pre-PR #39 identities over the
merged canonical implementations. Reconcile A2-owned extractions only after A3/A6 agree
manifest fields, version tags, lifecycle and policy ownership.

| Gate | Exact prepared tests / required assertions | Owner before activation |
|---|---|---|
| Prepare -> EDA -> train identity | `test_cohort_lifecycle.py::test_lock_eda_training_reuses_all_exact_partitions`, `test_active_cohort_reuse.py::test_eda_and_prepared_split_reuse_exact_ordered_membership`; compare all ordered partitions and source/identity references with splitter forbidden during restore. | A2/A3/A6 |
| No implicit preparation | `test_eda_api_integration.py::test_no_cohort_is_not_prepared_by_get`, `test_active_cohort_reuse.py::test_missing_cohort_never_creates_training_membership`; GET and failed recovery must not create manifests or runs. | A2/A6 |
| Invalidation boundaries | `test_changed_split_config_invalidates_but_feature_ui_changes_preserve`, `test_eda_options_change_identity_without_new_membership`, `test_expected_policy_versions_reject_stale_cohort`; split/material policy invalidates cohort, EDA-only options/approved roles invalidate analysis only. | A2/A3/A6 |
| Immutable verified membership | `test_artifact_and_dataset_corruption_fail_closed`, `test_manifest_changes_after_recovery_fail_closed`, `test_prepared_uses_validated_copy_if_public_frame_changes`; exact copies, fingerprints, class semantics and duplicate/index-label safety. | A2 |
| Publication and concurrency | `test_stale_preparation_cannot_activate_after_config_change`, `test_superseded_concurrent_job_cannot_activate`, `test_activation_failure_leaves_only_unreferenced_manifest`, `test_dataset_changed_during_preparation_cannot_publish`, `test_changed_config_during_training_rolls_back_and_preserves_history`. Add explicit restart/INTERRUPTED verification after A6 defines revision handling. | A3/A6 |
| Disclosure and cloud boundary | `test_target_suppression_is_consistent_everywhere_and_cloud_request_is_empty_of_eda`, `test_missing_or_invalid_server_policy_fails_closed`, `test_actual_agent_request_withholds_an_available_eda_response`, `test_failed_preparation_counts_cannot_bypass_cloud_guard_via_job_status`; no complementary cells, raw PII, identity/config/job payloads or unapproved narrative in any provider request. | A2/A5/A6 |
| Actual public UI | Prepare/poll -> available/suppressed/unavailable charts -> training using same revision; backend errors/stale session recovery; no mock-mode substitution. Current page tests already cover display/error/disclosure states. | A2/A6 |

After approved reconciliation, the focused command in that reconciled checkout is:

```text
python -m pytest tests/test_active_cohort_reuse.py tests/test_cohort_lifecycle.py tests/test_eda_api_integration.py -q
```

The three files above are **not** part of this publication and have **not** been verified
against latest main in this task. Their preserved baseline is `6edd56e` plus uncommitted
multi-owner work. They cannot replace the mandatory main/new-PR regressions or prove
production adoption. On adoption, make these cases mandatory in the normal suite;
do not add historical-Git or missing-interface skip fallbacks. Use only explicit
synthetic-test settings until a real-data disclosure policy is approved.

## Publication state

PR #25/#26/#38/#39 are merged. PR #37 is the pending A4 integration, not part of A2. PR #29 stays superseded/closed. PR #40 is green,
conflict-free and Ready for Review; Islam is requested. No approval or merge was made.
The owner authorizes publication of the ten-file candidate on
`codex/a2-submission-readiness` as a separate Draft PR. This specific branch exception
does not change the general personal-branch, independent-review or merge requirements.
It is based directly on main and contains none of PR #40's materializer implementation
or tests. Shared task/context/changelog edits may require preserving both handoffs when
one PR merges first; no functional dependency on #40 is introduced.
No existing integration/PR branch or safety stash was rewritten.
