# Sieve Demo-Readiness Guide & Checklist (T-039 / T-040)

This guide covers one-command setup, offline demo walkthrough, expected runtimes, TabPFN v2 CPU/RAM notes, and the pre-demo checklist.

## 1. One-Command Setup & Launch

Run from the repository root:

```bash
python scripts/setup.py
python scripts/dev.py
```

- Backend API & OpenAPI docs: `http://localhost:8000` (`/docs`)
- Frontend React UI: `http://localhost:5173`
- Regenerate the 1,200-lead offline demo dataset (optional; already committed at `demo/demo_leads_1200.csv`):
  ```bash
  python scripts/make_demo_leads.py --verify
  ```
- Export the WBS workbook (T-040):
  ```bash
  python scripts/export_wbs.py
  ```

## 2. Offline / No-LLM Guarantee (BR-005)

Sieve works 100% offline with no Groq `LLM_API_KEY` and no internet access:
- Leave `LLM_API_KEY` unset (or empty) in `backend/.env`.
- The Assistant panel displays the clear "LLM unavailable" notice while Upload, Setup, Data Quality, Explore (EDA), Models, Explain (SHAP), Rank new leads (Score), and Export all operate locally.
- Uploaded files never leave the local backend.

## 3. Recommended Live Demo Walkthrough (~3–4 minutes)

1. **Step 1 — Upload (`/upload`)**: Click **Load offline demo dataset (1,200 leads)** (`POST /api/v1/sessions/demo`). It loads `demo/demo_leads_1200.csv` (1,200 synthetic B2B leads, 240 accounts, 26.67% conversion rate) with recommended target (`converted`), features, metric (`pr_auc`), and `k=30`.
2. **Step 2 — Setup (`/setup`)**: Show target selection, prediction moment ("before contacting the client"), feature confirmation, and optional `account_id` group split.
3. **Step 3 — Data Quality (`/quality`)**: Confirm zero blockers and zero leakage warnings on confirmed features (optionally mention `leaky_leads.csv` / `pii_leads.csv` detection fixtures).
4. **Step 4 — Explore (`/explore`)**: Show aggregate conversion rate and Plotly charts computed strictly on the training cohort (720 rows).
5. **Step 5 — Models (`/models`)**: Click **Train**. Show:
   - Leakage-safe 60/10/10/20 split (`720 / 120 / 120 / 240`), sufficiency gate (`>=20` positives and negatives per partition), and train-only preprocessing (`A2 T-015`).
   - Validation-only model selection comparing Logistic Regression, Random Forest, XGBoost, and TabPFN v2 against `random_ranking` and `prior_rate` baselines.
   - Calibration Brier score (Platt / isotonic / fallback to relative ranking) and single-touch holdout test metrics with 95% bootstrap confidence intervals.
6. **Step 6 — Explain (`/explain`)**: Show Global feature importance chart (SHAP / leave-one-out for TabPFN), causal disclaimer, and Local single-lead explanation for row #0.
7. **Step 7 — Rank new leads (`/score`)**: Upload a new CSV (or reuse feature columns from `demo/demo_leads_1200.csv`), show calibrated probability vs relative score label, unseen-category warnings if applicable, and **Download ranked CSV**.
8. **Step 8 — Export (`/export`)**: Show consolidated local report (model comparison, calibration, global SHAP, latest scoring summary, limitations, overrides) and click **Download report**.

## 4. TabPFN v2 CPU Timing & RAM Notes

- **License**: TabPFN v2 (`ModelVersion.V2`, `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`) uses the Prior Labs License v1.1 (attribution recorded in `THIRD_PARTY_NOTICES.md`).
- **CPU cap**: Restricted to `<= 1,000` training rows on CPU (`720` train rows on `demo_leads_1200.csv`, so all 4 models run end-to-end on CPU). Datasets with `> 1,000` training rows (such as UCI Bank Marketing at `24,705` train rows) gracefully skip TabPFN v2 with an explicit reason while LR, RF, and XGBoost complete normally.
- **Weights cache**: Requires the local `~27.7 MiB` v2 checkpoint cached on disk for offline execution; if absent, TabPFN v2 is gracefully skipped without crashing.
- **Measured demo timings on CPU (`demo/demo_leads_1200.csv`, 2-core Intel i5-3230M, 3-seed mean from `A3_EVIDENCE/results/c1_demo_leads.json`)**:
  - LR + RF + XGBoost mean training + inference: `~0.97s` combined (`LR 0.021s / 0.001s`, `RF 0.804s / 0.053s`, `XGBoost 0.088s / 0.004s`).
  - Including TabPFN v2 on CPU (`720` train rows): mean TabPFN train `0.536s`, infer `73.01s`; total 4-model wall time `147.6–158.2s`, peak RSS `548.4 MiB`.
  - Recommendation for a tight 5-minute pitch: uncheck TabPFN for a sub-5-second live training demo, or pre-train once before presenting to show the full 4-model comparison including TabPFN v2.

## 5. Pre-Demo Checklist

- [ ] `python scripts/dev.py` starts both backend (`:8000`) and frontend (`:5173`) cleanly.
- [ ] `GET /api/v1/health` returns `status: ok` (verify `tabpfn.available` if planning to include TabPFN live).
- [ ] Offline demo button loads `demo/demo_leads_1200.csv` (1,200 rows) with zero network access.
- [ ] Browser opens cleanly at `http://localhost:5173/upload`.
- [ ] Sample new-leads CSV ready on disk for Step 7 (`/score`) upload.
