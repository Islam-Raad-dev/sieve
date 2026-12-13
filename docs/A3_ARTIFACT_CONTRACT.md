# A3 Artifact Contract

Persisted local artifacts written by A3 (`backend/app/ml/train.py`, `backend/app/ml/storage.py`) under `<session>/runs/`.
All schema additions in this contract are optional/additive (`schema_version = 1` for run metadata and experiment records; `schema_version = 2` for A2 split artifacts).

## Persisted Files and Fields

| File | Field | Meaning | Verifying Test |
|---|---|---|---|
| `runs/<run_id>/metadata.json` | `schema_version`, `run_id`, `model_type`, `seed`, `target`, `classes` | Run identity, model family, RNG seed, target column, binary class order `[0, 1]` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `split_artifact_ref` | Session-relative path to A2 split provenance (`runs/<run_id>/split.json`); `null` for legacy runs | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json`, `runs/<run_id>/experiment_record.json` | `split_level` | Durable split-level discriminator (`"full"` = verified Full split artifact with inner calibration/selection membership; `"outer"` or `null` = historical outer-only). Both documents must agree; `"full"` runs missing Full split fields are rejected (`verify_run_split_level`) and never downgraded to outer-only | `test_ml_artifact_contract.py::test_new_full_runs_persist_split_level_full_in_both_documents`, `test_declared_full_run_with_missing_full_split_fields_is_rejected`, `test_historical_outer_only_control_without_split_level_still_passes`, `test_split_level_mismatch_between_metadata_and_experiment_record_rejected` |
| `runs/<run_id>/metadata.json` | `positive_label` | Configured positive-class label string matching `split.json["positive_label"]` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `split_class_balance` | Effective per-partition class counts (`train`, `calibration`, `selection`, `test`, `valid`) matching `split.json["effective_class_balance"]` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `dataset_fingerprint` | `{sha256, rows, columns}` of training dataset CSV matching `experiment_record.json["dataset"]` and `split.json["dataset"]` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `preprocessing_version` | Preprocessor format tag (`"a2_t015-v1"` for A2 T-015 `ModelPreprocessor`; `null` for legacy) | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `preprocessing_metadata` | Serialized `describe_fitted_preprocessor(pipeline)` output (profile, columns, output representation, categorical indices) | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/metadata.json` | `output_representation`, `categorical_indices` | Transformed matrix type (`"dense_float64"` or `"pandas_dataframe"`) and categorical column indices | `test_ml_split_wiring.py` / `test_ml_artifact_contract.py` |
| `runs/<run_id>/metadata.json` | `fit_mode` | TabPFN fit mode (`"fit_preprocessors"` or `"fit_with_cache"`); `null` for non-TabPFN (legacy TabPFN `null` resolves via `effective_tabpfn_fit_mode` to `"fit_preprocessors"`) | `test_ml_artifact_contract.py::test_tabpfn_fit_mode_persisted_in_metadata_and_record` (stubbed estimator; live weights `UNVERIFIED`) |
| `runs/<run_id>/metadata.json` | `score_type`, `calibration_method` | `"calibrated"` (`"platt"` / `"isotonic"`) when calibrated, `"relative"` (`"uncalibrated"`) otherwise | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/experiment_record.json` | `dataset`, `split_artifact_ref`, `split_class_balance` | Dataset fingerprint, split ref, and per-partition class counts (identical to `metadata.json` / `split.json`) | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/experiment_record.json` | `preprocessing_version`, `preprocessing_metadata`, `fit_mode` | Same preprocessing lineage and TabPFN `fit_mode` recorded on `RunMetadata` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/experiment_record.json` | `calibration` | `CalibrationReport` (selected method, `score_type`, Brier, log-loss, ECE, bins) populated for calibrated runs | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/experiment_record.json` | `selected_for_test`, `test_evaluation_count`, `test_metrics`, `test_confidence_intervals` | `true` / `1` / single-touch holdout metrics + deterministic 95% bootstrap CIs (T-037) on winner only; `false` / `0` / `null` otherwise | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract`, `test_ml_eval_and_xgboost.py` |
| `runs/<run_id>/calibrator.joblib` | Fitted `ProbabilityCalibrator` | Present iff `score_type == "calibrated"`; absent for `"relative"` runs | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/pipeline.joblib`, `model.joblib` | Fitted A2 `ModelPreprocessor` + fitted estimator | Fit on train split only; read-only at inference | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |
| `runs/<run_id>/split.json` | `schema_version` (`2`), `positive_label`, `dataset`, `effective_class_balance`, `train`/`calibration`/`selection`/`test` | A2 Full Level 4-way split provenance persisted per run | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract`, `test_split.py` |
| `runs/evaluation.json` | `selected_run_id`, `selected_model`, `run_ids`, `models`, `baselines` | Authoritative session selection summary; `selected_run_id` is always in `run_ids` and in `models` with `status == "ok"` | `test_ml_artifact_contract.py::test_run_metadata_experiment_record_and_evaluation_contract` |

## Selection & Atomicity Guarantees

- `runs/evaluation.json` is the canonical source of truth for the selected run; `selected_run_id` is validated before write to belong to the successful (`status == "ok"`) candidates.
- No run is marked `selected_for_test = true` without `runs/evaluation.json`: standalone `train_*_run` helpers always write `selected_for_test = false`, and `train_models_job` rolls back newly created run artifacts if writing `runs/evaluation.json` fails (`test_ml_artifact_contract.py::test_nothing_marked_selected_without_evaluation_json`).
- **TabPFN explainability note**: TabPFN has no native SHAP explainer in A3; any leave-one-feature-out attribution is feature ablation, never SHAP.

## Legacy Compatibility (`app.ml.legacy_compat`)

- `StringCategoryCaster`, `extract_feature_metadata`, `temporary_prepare_split`, `temporary_build_preprocessor`, and `temporary_partition_validation_split` remain re-exported from `app.ml.contracts`.
- `StringCategoryCaster.__module__` is preserved as `"app.ml.contracts"` so pre-relocation and post-relocation `pipeline.joblib` pickles resolve identically (`test_ml_artifact_contract.py::test_legacy_compat_reexports_and_pickle_identity`).
- Two external older LR golden fixtures reported on another branch are **UNVERIFIED** here because those fixture files are not present in `main`.
