# Sieve — Team Final Status & Verified Figures for Report / Slides

- **Date:** 2026-12-12
- **Source branch:** `islam.dev` (synced with `origin/main` through PR #25, PR #26, PR #27, PR #28, PR #31, PR #32)
- **Purpose:** Concise handoff listing what is done, what remains, who owns each remaining item, and every verified post-integration figure the team may cite in the Final Report (`T-043`) and Pitch Slides (`T-044`).

---

## 1. Software Verification Summary (Fresh Post-A2 Integration Runs)

| Gate | Command | Result | Source / Notes |
|---|---|---|---|
| Backend full test suite | `cd backend && .venv/bin/python -m pytest -v` | **1,142 passed, 12 skipped, 0 failed** (384.5s) | 11 skips: optional `langgraph` not installed; 1 skip: local `xgboost==3.4.1` vs `3.2.0` pin in `test_preprocess_integration.py` |
| Backend A3 ML subset | `cd backend && .venv/bin/python -m pytest tests/test_ml_*.py -v` | **168 passed, 0 skipped, 0 failed** (167.4s) | Subset of full suite (do not sum). Includes both real TabPFN v2 CPU smoke & offline reload tests |
| 4-Model A2→A3→A4 HTTP E2E | `cd backend && .venv/bin/python -m pytest tests/test_e2e_a2_a3_a4.py -q` | **5 passed, 0 failed** (105.6s) | Subset of full suite. Covers LR, RF, XGBoost, real TabPFN v2 on CPU, and T-048 `heavy_operation()` guard |
| Backend lint & formatting | `cd backend && .venv/bin/ruff check . ../scripts` + `ruff format --check` | **All checks passed** (36 touched files formatted) | Clean |
| OpenAPI contract | `backend/.venv/bin/python scripts/export_openapi.py && git diff --exit-code docs/openapi.json` | **15 paths, zero diff** | All 11 allowlisted tools real; zero 501 endpoints |
| Frontend lint, test & build | `cd frontend && npm run lint && npm test && npm run build` | **ESLint/Prettier clean; 14 files / 92 tests passed; Vite build clean (85 modules)** | Includes `ModelsPage` (11), `UploadPage` (10), `ExplainPage` (2), `ScorePage` (2), `EdaPage` (2), `ExportPage` (3), `ChatPanel` (2) |
| WBS Excel export | `cd backend && .venv/bin/python -m pytest tests/test_export_wbs.py -q` | **2 passed** | Verified against updated 48-task `TASKS.md` |
| Playwright browser E2E (`T-036`) | `npx playwright test` (spec at `frontend/e2e/workflow.spec.js`) | **UNVERIFIED** | `@playwright/test` not installed in this environment; companion FastAPI demo E2E (`test_offline_demo_session_full_workflow_e2e`) PASSED |

> **Important reporting rule:** Software test counts across overlapping scopes (e.g., `168` A3 tests and `5` E2E tests are subsets of the `1,142` backend total) must **never** be summed together.

---

## 2. Verified Predictive Benchmark Numbers (Post-A2 T-015 + PR #25 Full Level)

All runs below executed through the final production training path (`build_preprocessor` A2 `a2_t015-v1` + `prepare_split_with_provenance(..., full_level=True)` with zero temporary adapters) on a 2-core Intel Core i5-3230M CPU, 3.4 GiB RAM, Python 3.12.3.

### 2.1 Synthetic Offline Demo Dataset (`demo/demo_leads_1200.csv`, 1,200 rows, 320 positives = 26.67%, K=30, 3 seeds `42–44`)
Source: `A3_EVIDENCE/results/c1_demo_leads.json` (git-excluded evidence package; reproducible via `scripts/make_demo_leads.py --verify`).

| Model | Pre-T-015 (Old) Sel PR-AUC | **Post-A2 (Final) Sel PR-AUC (Mean ± Std)** | Selected (3 seeds) | Seed 42 Sel → Test PR-AUC [95% Bootstrap CI] | Seed 42 Brier (Uncal → Sel) | Mean Train / Infer (s) |
|---|---:|---:|---:|---|---:|---:|
| Logistic Regression | `0.5308 ± 0.0876` (2/3) | **`0.5308 ± 0.0876`** | 1/3 (seed 42) | `0.6032` → **`0.6607`** `[0.5502, 0.7733]` (Test P@30 `0.6667`, Test Brier `0.1387`) | `0.2096 → 0.1636` (Platt) | `0.021` / `0.001` |
| Random Forest | `0.5045 ± 0.0364` (1/3) | **`0.5223 ± 0.0513`** | 1/3 (seed 43) | `0.5485` → n/a (not selected) | `0.2019 → 0.1704` (Platt) | `0.804` / `0.053` |
| XGBoost | `0.4672 ± 0.0711` (0/3) | **`0.4737 ± 0.0747`** | 1/3 (seed 44) | `0.4184` → n/a (not selected) | `0.2237 → 0.1887` (Platt) | `0.088` / `0.004` |
| TabPFN v2 (`fit_preprocessors`) | `0.5278 ± 0.0697` (0/3) | **`0.5243 ± 0.0730`** | 0/3 | `0.5939` → n/a (not selected; Sel P@30 `0.5667`) | `0.1680 → 0.1680` (uncalibrated/relative) | `0.536` / `73.010` |
| `random_ranking` baseline | — | Seed 42: `0.2576` | — | `0.2576` → `0.2973` (Test P@30 `0.2667`) | `0.3446` (Test `0.3040`) | — |
| `prior_rate` baseline | — | Seed 42: `0.2667` | — | `0.2667` → `0.2667` (Test P@30 `0.2667`) | `0.1956` (Test `0.1956`) | — |

- **Peak RSS (all 4 models incl. TabPFN v2 on 720 train rows):** `548.39 MiB`; wall time `147.6–158.2s` per seed.
- **Seed-sensitivity takeaway (honest framing):** Three different models won across the 3 seeds (LR on 42, RF on 43, XGB on 44); differences are within noise on a 120-row selection split and synthetic data does not generalize to real CRMs.
- **Same-seed repeatability (`C5`):** `exact_metric_and_selection_match = True` (`test_evaluation_count = 1`).

### 2.2 UCI Bank Marketing Secondary Benchmark (`bank-additional-full.csv`, CC BY 4.0, 41,176 dedup rows, 4,639 pos = 11.27%, pre-contact features only, K=200, 5 seeds `42–46`)
Source: `A3_EVIDENCE/results/c2_uci_bank.json`.

| Model | Pre-T-015 (Old) Sel PR-AUC | **Post-A2 (Final) Sel PR-AUC (Mean ± Std)** | Selected (5 seeds) | Seed 42 Sel → Test PR-AUC [95% Bootstrap CI] | Seed 42 Brier (Uncal → Sel) | Mean Train / Infer (s) |
|---|---:|---:|---:|---|---:|---:|
| Random Forest | `0.4633 ± 0.0225` (3/5) | **`0.4656 ± 0.0220`** | 3/5 (42, 43, 46) | `0.4595` → **`0.4774`** `[0.4436, 0.5181]` (Test P@200 **`0.7350`**, Test Brier `0.0755`) | `0.1556 → 0.0773` (Platt) | `7.289` / `1.176` |
| XGBoost | `0.4643 ± 0.0268` (2/5) | **`0.4682 ± 0.0280`** | 2/5 (44, 45) | `0.4567` → n/a (not selected) | `0.1550 → 0.0772` (Platt) | `0.994` / `0.039` |
| Logistic Regression | `0.4414 ± 0.0178` (0/5) | **`0.4412 ± 0.0177`** | 0/5 | `0.4490` → n/a (not selected) | `0.1711 → 0.0792` (Platt) | `2.176` / `0.007` |
| TabPFN v2 | Skipped 5/5 | **Skipped 5/5** | 0/5 | Gracefully skipped: `24,705` train rows > `1,000` CPU cap | — | — |
| `random_ranking` baseline | — | Seed 42: `0.1102` | — | `0.1102` → `0.1088` (Test P@200 `0.0700`) | `0.3362` (Test `0.3309`) | — |
| `prior_rate` baseline | — | Seed 42: `0.1127` | — | `0.1127` → `0.1127` (Test P@200 `0.1127`) | `0.1000` (Test `0.1000`) | — |

- **Peak RSS:** `828.25 MiB`; wall time `82.5–119.4s` per seed.
- **Seed-sensitivity takeaway:** RF (`0.4656 ± 0.0220`, 3/5) and XGBoost (`0.4682 ± 0.0280`, 2/5) are within seed noise of each other (`0.0026` gap), while both outperform LR (`0.4412 ± 0.0177`) and beat `prior_rate` (`0.1127`) by >4× on PR-AUC and >6.5× on Test Precision@200 (`0.7350` vs `0.1127`).
- **Calibration takeaway:** On UCI (`4,117` calibration rows >= `1,000`), Platt/isotonic calibration cut Brier roughly in half across class-reweighted models (`~0.155–0.171` → `0.077–0.079`, beating `prior_rate` `0.1000`).
- **LeadForge (`shaypal5/leadforge-lead-scoring-v1`):** `NOT VERIFIED` — MIT license card checked in `docs/BRD.md` §13, local file download unavailable (`data/leadforge` absent).
- **A4 TabPFN KV-cache / SHAP timing:** Belongs to Kareem's A4 evidence package (`Sieve_A4_Final_Report_Draft.docx` Table 4); do not duplicate as A3 measurements.

---

## 3. Task-by-Task Final Status & Ownership of Remaining Work

| Tasks | Status | What is Done | What Remains / Owner |
|---|---|---|---|
| `T-001`, `T-003`–`T-006`, `T-008`–`T-012`, `T-014` | `COMPLETED` | Core foundation, upload, setup, quality, warning overrides merged on `main` | Done |
| `T-002`, `T-007`, `T-013`, `T-031` | `NEEDS_REVIEW` | Implemented & tested on `main` (foundation, frontend shell, leakage/PII detection, LangGraph agent) | Teammate sign-off review (Heba / Kefah / Nataly / any reviewer) |
| `T-015`, `T-016` | `COMPLETED` | Merged via PR #26 & PR #25; wired into production A3 & A4 on `islam.dev` | Azzahraa to review `train.py` wiring & `tests/test_split.py` alignment in this PR |
| `T-017`, `T-018` | `COMPLETED` | Wired `_run_eda` to `main`'s `app/data/eda.py` on training cohort + enhanced `EdaPage.jsx` + tests (zero 501) | Azzahraa/team to decide disposition of open draft PR #29 (`eda_core.py`) |
| `T-019`–`T-024`, `T-037`, `T-046`, `T-047` | `COMPLETED` | All 4 core models, Full Level split, A2 preprocessing, calibration, comparison, sufficiency gate, class weighting, 95% bootstrap CIs, `fit_mode`, rollback hardening, fresh post-A2 benchmarks | Done (Islam) |
| `T-025`–`T-028` | `COMPLETED` | Multi-model SHAP (LR/RF/XGB/TabPFN), calibrated/relative scoring, API wiring, `ExplainPage`/`ScorePage`, 4-model E2E | Kareem to review `loader.py`, `score.py`, `shap_explain.py`, `ExplainPage.jsx`, `ScorePage.jsx` & confirm Legacy LR Replay compat |
| `T-029`, `T-030`, `T-032` | `COMPLETED` | All 11 allowlisted tools real, PII-safe LLM input builder, progressive SSE `delta`+`message` streaming in `graph.py`/`chat.py`/`ChatPanel.jsx` | Nataly to review streaming & `llm_input.py` additions |
| `T-033`, `T-034`, `T-035`, `T-040`, `T-048` | `COMPLETED` | Dashboard, Export (now incl. SHAP & scoring summary), expiry, WBS export, T-048 heavy guard on training + SHAP + scoring | Kefah to review `export.py`, `sessions.py`, `builtin.py` guard wiring |
| `T-039`, `T-041` | `COMPLETED` | Offline 1,200-lead demo dataset + `POST /sessions/demo` + Upload button + `docs/DEMO_GUIDE.md`; UCI CC BY 4.0 verified, LeadForge status recorded in `docs/BRD.md` §13 | Done |
| `T-036` | `IN_PROGRESS` | Playwright spec (`frontend/e2e/workflow.spec.js`) + passing FastAPI full demo E2E | Run `npx playwright test` on a machine with `@playwright/test` installed (A6 / any teammate) |
| `T-038` | `NOT_STARTED` | Deferred per 2026-12-11 team decision (local `ExperimentRecord` JSON used for MVP) | Post-capstone (optional) |
| `T-042` | `BLOCKED` | Software workflow ready; cannot fabricate participant results | Needs actual non-technical participants (Heba / Kefah / team) |
| `T-043`, `T-044`, `T-045` | `IN_PROGRESS` / `NOT_STARTED` / `BLOCKED` | Verified figures ready in this file + `A3_EVIDENCE/` + Kareem's A4 draft + `docs/DEMO_GUIDE.md` | **Team (all 6 members):** integrate final `.docx` report (`T-043`, due 17 Dec), build slides (`T-044`, due 17 Dec), run pitch rehearsal (`T-045`, pitch 18–19 Dec) |
