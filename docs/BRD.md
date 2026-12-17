# Sieve: Business Requirements Document

Status: DRAFT v0.1 (2026-11-25). Requirements are the single source of truth for scope;
other docs reference IDs. Change a requirement only with a Change Log entry (section 14).

## 1. Executive summary
Sieve helps non-technical startup sales users decide which leads to contact first. A user
uploads a CRM CSV of historical leads with known outcomes; Sieve checks data quality and
leakage, trains and compares Logistic Regression, XGBoost, and TabPFN for ONE
task, binary lead-conversion classification, explains the results, and ranks new leads.
A chat assistant (Qwen on Groq) can drive the same tools but only ever sees
summaries. Samsung Innovation Campus capstone, team DataHolics (Group 23).

## 2. Problem
Sales teams have more leads than time. Prioritization often relies on intuition or
inconsistent rules. General tools (spreadsheets, AutoML, chat assistants) do not guide a
non-expert through data suitability, leakage, fair evaluation, and explanation.

## 3. Objectives
1. A repeatable, guided workflow from CSV to a ranked lead list with explanations.
2. Honest results: data problems, leakage, and limitations are shown, not hidden.
3. A fair comparison of traditional models and an experimental tabular foundation model.

## 4. Users and personas
| Persona | Needs |
|---|---|
| Startup founder doing sales | Quick, trustworthy prioritization without data science skills |
| Sales manager | Rank the pipeline, understand why, export results for the team |
| Capstone evaluators / mentors | Sound methodology, clear limitations, working demo |

Stakeholders: the six team members, the instructor and mentors. Team roles: see `TASKS.md`.

## 5. MVP scope
Upload and inspection, target and prediction-moment setup, data-quality/leakage/PII report,
EDA, preprocessing and leakage-aware splitting, Logistic Regression + XGBoost with
baselines, evaluation and comparison, SHAP explanations, new-lead scoring and ranking,
dashboard, export, and a minimal chat that calls at least one real tool.

## 6. Out of scope
Regression, forecasting, general-purpose data-science agent features, arbitrary code
execution, CRM integrations, automated emailing or outreach, autonomous sales decisions,
multi-tenant or distributed infrastructure.

## 7. Requirements
Priority: `MUST` (MVP), `SHOULD` (planned if time allows), `COULD` (optional).

### Business requirements
| ID | Requirement | Priority |
|---|---|---|
| BR-001 | Help non-technical sales users prioritize leads using historical data with known outcomes. | MUST |
| BR-002 | Support exactly one task: binary lead-conversion classification. | MUST |
| BR-003 | Support decisions, never replace them: never promise that a lead will convert. | MUST |
| BR-004 | Uploaded data stays on the local backend; only tool summaries go to the cloud LLM, and the user is told so. | MUST |
| BR-005 | The core workflow works without the LLM (no key, offline, cloud error) and without TabPFN. | MUST |

### Functional requirements
| ID | Requirement | Priority |
|---|---|---|
| FR-001 | Upload a CSV; validate type, size, encoding, and parsing; reject empty or malformed files with a clear message. | MUST |
| FR-002 | Show a dataset inspection: rows, columns, types, missing counts, sample records, memory use. | MUST |
| FR-003 | User selects the target column and positive label, describes the prediction moment, and confirms features. | MUST |
| FR-004 | Quality report: missing values, duplicate rows and IDs, inconsistent types, invalid values, high cardinality, class imbalance, sample size, target validity. Every finding is BLOCKER, WARNING, or INFO. | MUST |
| FR-005 | Detect suspected leakage (features not available at the prediction moment). | MUST |
| FR-006 | Detect likely PII columns and exclude them from features by default. | MUST |
| FR-007 | A WARNING may be overridden only after explicit acknowledgement, recorded in the experiment record and exports. BLOCKERs cannot be overridden. | MUST |
| FR-008 | EDA: conversion rate, target distribution, feature distributions, missingness, conversion by feature, correlations. Insights are descriptive, never causal. | MUST |
| FR-009 | Preprocessing (imputation, encoding, scaling) is fitted on training data only. | MUST |
| FR-010 | Leakage-aware split: chronological when time-based, group-based when entities repeat, otherwise stratified; fixed seed; duplicates across splits detected. | MUST |
| FR-011 | Train Logistic Regression and XGBoost; always include random-ranking and prior-rate baselines. | MUST |
| FR-012 | TabPFN as a core model (team decision, 2026-12-11); if unavailable or over its limits, skip it with a reason. | MUST |
| FR-013 | Declare the primary metric before training; select on validation/CV only; touch the test set once; report precision, recall, F1, ROC-AUC, PR-AUC, and Precision@K with K asked from the user. | MUST |
| FR-014 | Report calibration (curve, Brier score). | SHOULD |
| FR-015 | Compare models under the same split, preprocessing, and seed, including training and inference time and limitations. | MUST |
| FR-016 | Provide Global and Local SHAP explanations for Logistic Regression, Random Forest and XGBoost, with a non-causal disclaimer on every explanation. For TabPFN v2, explicitly show that SHAP explanations are unavailable in the current release. | MUST |
| FR-017 | Score and rank new leads using Logistic Regression, Random Forest, XGBoost or TabPFN v2. Verify model version and feature schema. Provide SHAP factors where available for Logistic Regression, Random Forest and XGBoost. Show explicit factor unavailability for TabPFN v2 while retaining scoring and ranking. Label uncalibrated scores as relative rankings and reserve probability labels for calibrated scores. | MUST |
| FR-018 | Dashboard summarizing data, quality, models, important features, ranking, warnings, limitations. | SHOULD |
| FR-019 | Export a report including warnings, user overrides, and limitations. | SHOULD |
| FR-020 | Chat assistant that calls allowlisted tools (at least one real tool in the MVP) and explains their outputs. | MUST |
| FR-021 | Save an ExperimentRecord for every training run (schema in `backend/app/schemas/experiment.py`). | MUST |
| FR-022 | Delete a session and all its data on request; sessions expire after a configurable time. | MUST |
| FR-023 | Long work runs as background jobs with a status endpoint; jobs interrupted by a restart are marked INTERRUPTED. | MUST |

### Non-functional requirements
| ID | Requirement | Priority |
|---|---|---|
| NFR-001 | No arbitrary code execution. LLM tool calls are validated against Pydantic schemas; invalid calls are rejected, never auto-corrected. | MUST |
| NFR-002 | The LLM never computes metrics, statistics, probabilities, or predictions; deterministic Python tools do. | MUST |
| NFR-003 | LLM input is built in one function and contains only tool summaries: no raw rows, PII, or whole files. | MUST |
| NFR-004 | Uploaded content is untrusted data, never instructions; the UI renders it as plain text. | MUST |
| NFR-005 | The backend validates all input; session IDs are server-generated; all paths stay inside the session root. | MUST |
| NFR-006 | Secrets (`LLM_API_KEY`) live only in `backend/.env`; never in the frontend, logs, or Git. | MUST |
| NFR-007 | One API error format `{"error": {"code", "message"}}`; technical details only in server logs. | MUST |
| NFR-008 | Reproducibility: fixed seeds, recorded configs and library versions. | MUST |
| NFR-009 | Graceful degradation: missing LLM or TabPFN shows a reason and never crashes the app. | MUST |
| NFR-010 | Setup, run, and test commands work on Windows, macOS, and Linux. | MUST |
| NFR-011 | Every API call has loading, empty, and error states; keyboard-accessible, labelled forms. | SHOULD |
| NFR-012 | Logs never contain dataset content. | MUST |

### Acceptance criteria
| ID | Criterion | Covers |
|---|---|---|
| AC-001 | Uploading `clean_leads.csv` returns and shows its inspection. | FR-001, FR-002 |
| AC-002 | `empty.csv`, `malformed.csv`, and non-CSV files return the standard error format. | FR-001, NFR-007 |
| AC-003 | A session ID such as `../x` is rejected. | NFR-005 |
| AC-004 | `single_class.csv` and `tiny.csv` produce a BLOCKER. | FR-004 |
| AC-005 | The leakage detector flags `converted_flag_copy` and `deal_stage` in `leaky_leads.csv`, and `duration` in UCI Bank Marketing for "before contacting". Measured in `docs/detection_evaluation.md`. | FR-005 |
| AC-006 | `full_name`, `email`, `phone`, `notes` in `pii_leads.csv` are flagged and excluded by default; the user confirms or corrects them in Setup. Measured in `docs/detection_evaluation.md`. | FR-006 |
| AC-007 | The model comparison always lists random-ranking and prior-rate baselines. | FR-011, FR-015 |
| AC-008 | Every explanation carries the non-causal disclaimer. | FR-016 |
| AC-009 | With no API key, the app works and the chat shows "LLM unavailable" with the reason. | BR-005, NFR-009 |
| AC-010 | LLM input built from `pii_leads.csv` contains none of its PII values. | NFR-003 |
| AC-011 | A job running during a backend restart is reported as INTERRUPTED. | FR-023 |
| AC-012 | With `duplicate_entities.csv`, no `account_id` appears in both train and test. | FR-010 |

## 8. Configurable thresholds
Single file: `backend/app/config/thresholds.json`. All values are `[ASSUMPTION]` defaults
until the team confirms them.

| Key | Default | Effect |
|---|---|---|
| `min_rows` | 100 | Fewer rows → BLOCKER |
| `min_minority_class_count` | 20 | Fewer examples of the rarer class → BLOCKER |
| `missing_fraction_warning` | 0.30 | Column missing more than this → WARNING |
| `missing_fraction_blocker` | 0.95 | Target or confirmed feature missing more than this → BLOCKER |
| `high_cardinality_unique_ratio` | 0.5 | Categorical with unique/rows above this → WARNING |
| `high_cardinality_max_unique` | 100 | Categorical with more distinct values → WARNING |
| `severe_imbalance_minority_ratio` | 0.05 | Minority share below this → WARNING |
| `leakage_single_feature_auc` | 0.95 | A single column that predicts the target with ROC-AUC at or above this → high-risk leakage WARNING |
| `leakage_unusual_auc` | 0.80 | Single-column ROC-AUC at or above this (below the line above) → medium-risk leakage WARNING |
| `leakage_fill_pattern_auc` | 0.70 | Whether a column is filled in separates the classes with ROC-AUC at or above this → medium-risk leakage WARNING |
| `leakage_fill_pattern_high_auc` | 0.85 | Same fill-in check at or above this → high-risk leakage WARNING |
| `calibration_isotonic_min_rows` | 1000 | Fewer calibration rows → isotonic calibration is skipped and only Platt scaling is tried |
| `min_split_class_count` | 20 | Any split part (train, calibration, selection, test) with fewer converted or fewer not-converted leads → training refused |
| `min_split_groups` | 5 | Group split: any split part with fewer distinct groups → training refused |
| `min_calibration_rows_warning` | 1000 | Fewer calibration rows → a warning saved with the run (training continues) |
| `eda_demo_min_cell_count` | 5 | Minimum count for each cell in trusted synthetic-demo EDA; real or unverified uploads stay suppressed pending privacy approval |
| `pii_value_match_fraction` | 0.3 | Text column where at least this share of values looks like a phone number → likely PII |
| `pii_email_match_fraction` | 0.05 | Text column where at least this share of values are email addresses → likely PII |
| `pii_email_min_count` | 3 | …and at least this many email addresses |
| `max_upload_mb` | 50 | Larger uploads rejected (HTTP 413) |
| `session_expiry_hours` | 72 | Sessions older than this are refused (HTTP 410) |

## 9. Assumptions
- [ASSUMPTION] Uploads must be UTF-8 (with or without BOM); other encodings are rejected with advice.
- [ASSUMPTION] Threshold defaults in section 8.
- [ASSUMPTION] One user per backend (local tool), no authentication in the MVP.
- [ASSUMPTION] Historical data contains a binary outcome column.

## 10. Constraints
Three-week build (deadlines in `docs/PROJECT_CONTEXT.md`); six people with different AI tools;
consumer hardware; cloud LLM via Groq; licensing of datasets and TabPFN.

## 11. Risks
| Risk | Mitigation |
|---|---|
| Cloud LLM receives sensitive data | NFR-003: one input builder, per-tool field allowlist, tests with PII fixture (T-030); notice in chat UI |
| Prompt injection via column names or cell values | NFR-004: treat dataset text as quoted data, cap lengths, never follow it (T-030) |
| Groq unavailable, rate-limited (free tier), or terms unsuitable | BR-005: app fully usable without chat; rate-limit errors shown to the user |
| Leakage inflates results | FR-005, FR-010, leaky fixture tests |
| Synthetic data does not generalize | State as limitation in reports; secondary UCI benchmark |
| TabPFN license/compute limits | Core model (FR-012); skipped with a reason when unavailable or over its limits (BR-005, NFR-009); license checked in T-024 |
| Schedule (M1 due 2026-12-02, owners unassigned) | Mocks and contracts allow parallel work; small PRs |

## 12. Success criteria
All MUST requirements met and demonstrated end to end on a fixture or demo dataset; the
model comparison beats the baselines or honestly reports that it does not; the app runs
without the LLM; report, slides, and demo delivered on time.

## 13. Datasets and licenses (checked 2026-11-25)
| Dataset | Use | License | Citation / notes |
|---|---|---|---|
| LeadForge B2B Lead Scoring (`shaypal5/leadforge-lead-scoring-v1`, Hugging Face) | Primary, synthetic | MIT, according to the dataset card (read 2026-12-06). Confirm for the exact version downloaded (T-041). | Palachy Affek, S. LeadForge B2B Lead Scoring [Dataset]. Hugging Face. Target `converted_within_90_days`. The ready-made splits share accounts (about 93% of test accounts in the intermediate one), so make our own group split. `total_touches_all` is a deliberate leakage column; review `opportunity_*` / `expected_acv` too |
| UCI Bank Marketing (id 222) | Secondary benchmark, different domain | CC BY 4.0, verified on the UCI page on 2026-12-05 (`bank-additional`, 2014 release) | Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306. `duration` is leakage for "before contacting" |

Never combine the two datasets. Datasets are downloaded by script and never committed.

## 14. Change Log
| Date | Change | Reason |
|---|---|---|
| 2026-11-25 | Initial draft from AGENTS.md, BOOTSTRAP_PROMPT.md, and the SOTA proposal | Bootstrap (T-001) |
| 2026-11-25 | Decision: Streamlit replaced by React + FastAPI | Team's frontend choice. Impact: API layer, state on disk, extra frontend and integration work |
| 2026-11-25 | Decision: uploaded data stored on local disk per session, with delete action and expiry | Needed for React + API; refines "do not persist unnecessarily" |
| 2026-12-06 | LeadForge license and leakage notes (section 13), team-roles pointer (section 4); no requirement changed | Found while writing the capstone report (T-043) |
| 2026-12-16 | Clarified the model-specific SHAP and Score factor scope in FR-016 and FR-017. Both remain MUST. AC-008 continues to apply to every explanation. | Team-approved A4 release scope preserves TabPFN v2 scoring and ranking with explicit explanation and factor unavailability. |
