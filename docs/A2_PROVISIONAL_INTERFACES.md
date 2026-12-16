# A2 Full snapshot interfaces — provisional local contract v1

These interfaces are implemented, independently testable A2 components. They do not
approve a pre-training manifest, operator policy or session lifecycle. A3/A6 must
supply authentic current configuration/content/reference and hold/recheck their lock.
No storage, revision allocation, active-cohort discovery, splitter or training is added.

## Existing saved-run compatibility

`SplitArtifact` retains exactly its existing fields, types, defaults, validation and
schema versions. Its reusable `SplitArtifactContent` base contains the same fields
except `run_id`. JSON object field order / the schema required-list order may move;
there is no semantic schema change or artifact rewrite. Public `load_full_cohort`,
`load_train_rows`, `load_split_artifact` and PreparedSplit signatures are preserved.
Historical v1/outer-only readers keep their existing behavior; Full snapshot use
explicitly requires both saved inner memberships. OpenAPI is unchanged.

`_bind_full_snapshot(store, session_id, run_id, config, *, artifact, train,
semantics_version, sufficiency_policy_version, negative_label=None)` now shares the
existing canonical identity/target mapping. It binds an **already verified** snapshot;
it does not verify active lifecycle authority. None run_id yields None context run/ref,
never a fake run or saved path. Negative-label/signed-zero/version semantics remain those
from merged PR #39. Version tags are explicit caller inputs, never invented defaults.

## Snapshot consistency boundary

`FullSnapshotReference(session_id, revision, identity_sha256)` in `split_snapshot.py`
is an internal, frozen, strict local token. Revisions are positive JavaScript-safe
integers (1..2**53-1), independently of the content-based CohortIdentity digest. This
counter representation is provisional; A6 owns allocation/invalidation and any final
API mapping. It is not a production manifest format or authentication proof.

```python
snapshot = verify_full_snapshot(
    store, session_id, content, trusted_config,
    reference=owner_verified_reference,
    semantics_version=owner_semantics_version,
    sufficiency_policy_version=owner_sufficiency_version,
    source_frame=optional_source_frame,
)
loaded = snapshot.recover(trusted_config, current_reference=owner_current_reference)
prepared = snapshot.prepared(trusted_config, current_reference=owner_current_reference)
result = snapshot.split_result(trusted_config, current_reference=owner_current_reference)
# A3 later supplies its real run ID to the unchanged save_split_artifact(..., result).
```

`content` must be an explicit validated `SplitArtifactContent`, without run_id. The
verifier repeats native Full frame/membership/diagnostic checks against the actual
session dataset bytes and optional defensively copied source. It compares the resulting
canonical identity to the expected digest. It never reconstructs membership from a
seed/target label and never creates files or metadata.

Every operation requires a current reference and rejects mismatched session/revision/ID;
it revalidates source bytes and selects from a defensive frame copy. PreparedSplit keeps
all exact ordered Train/outer Valid/Cal/Selection/Test positions and existing target,
feature-order, class-balance and index-reset contracts. Train recovery retains original
index labels. Approved features cannot include target, group, time or confirmed PII.
`split_result` returns detached source-bound membership/diagnostics for the existing
A3 saver, excluding dataset and run_id; it grants no publication authority.

The lifecycle owner must authenticate the supplied token, ensure it is still active,
revalidate dataset/config/revision before publishing model artifacts and handle rollback.
Passing an old reference as "current" cannot be detected without that owner authority.
Tests explicitly demonstrate this limitation; matching self-attested hashes/revisions
are consistency, not an authorized pre-training lock. A caller must not forward these
objects, source rows or membership lists to a cloud LLM.

## EDA and training use

Use `loaded.analysis_identity(approved_columns, options, computation_version=...)`, then
the unchanged `compute_eda(loaded.train_rows, ..., loaded.context, ...)` and
`build_eda_charts(...)`. EDA settings/roles/disclosure never enter CohortIdentity.
A3 consumes the returned PreparedSplit once and associates the saved result with each
A3-allocated run ID; no second split is allowed. PII/source data remain local. No policy
or disclosure approval is implied by creating a content hash.

Full CSV parsing occurs once during snapshot construction; reuse performs no CSV parse.
Native validation still scans frames, checks group/time/class/duplicate constraints and
hashes source data. Defensive copies and derived frames allocate memory; neither these
operations nor configured dense-output estimates bound peak process memory. A6/A3 own
job/concurrency/resource policy; no global row cutoff or new budget is imposed here.

## Rollout and review

PR #40 contains these A2 seams/materialization. PR #41 contains optional injected UI
controls, a synthetic-only offline demo and the separate A5 release gate. A6's eventual
client and authentic state/reference mapping are still required. No core/session, A3,
A4, A5, REST schema, tool registry or production lifecycle implementation is changed.
After agreement, reconcile the preserved lifecycle prototype against current main;
do not replace canonical identities with its older implementations.
