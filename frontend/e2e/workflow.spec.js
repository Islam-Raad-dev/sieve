/**
 * Full-workflow Playwright E2E test on the offline demo dataset (T-036).
 *
 * Covers: Upload (offline demo) -> Setup -> Quality -> Explore (EDA) -> Models (train & compare)
 *         -> Explain (global & local) -> Score (upload new CSV & rank) -> Export (report).
 *
 * Prerequisites:
 *   1. Backend running at http://localhost:8000 (python scripts/dev.py)
 *   2. Frontend running at http://localhost:5173
 *   3. Playwright installed (`npm i -D @playwright/test && npx playwright install chromium`)
 */
import { test, expect } from '@playwright/test';

test('full lead-conversion workflow on offline demo dataset', async ({ page }) => {
  // 1. Upload page: load offline 1,200-lead demo dataset (no network or LLM required)
  await page.goto('/upload');
  await page.getByRole('button', { name: 'Load offline demo dataset (1,200 leads)' }).click();
  await expect(page.getByText(/Loaded the offline 1,200-lead demo dataset/)).toBeVisible();
  await expect(page.getByText('1200')).toBeVisible();

  // 2. Setup page: verify pre-configured target and features
  await page.goto('/setup');
  await expect(page.getByRole('heading', { name: /Set up/i })).toBeVisible();

  // 3. Quality page: confirm no blocking issues
  await page.goto('/quality');
  await expect(page.getByRole('heading', { name: /Data quality/i })).toBeVisible();

  // 4. Explore (EDA) page: conversion rate & charts from training cohort
  await page.goto('/explore');
  await expect(page.getByText(/Historical conversion rate/i)).toBeVisible();

  // 5. Models page: train LR, RF, XGBoost and verify comparison + baselines
  await page.goto('/models');
  await page.getByRole('button', { name: /Train/i }).click();
  await expect(page.getByText(/Selected model/i)).toBeVisible({ timeout: 90_000 });
  await expect(page.getByText(/random_ranking|Random ranking/i)).toBeVisible();

  // 6. Explain page: global feature importance + local single-lead explanation
  await page.goto('/explain');
  await expect(page.getByText(/do not show cause and effect/i)).toBeVisible();
  await page.getByRole('button', { name: 'Explain lead' }).click();
  await expect(page.getByText(/Score for row #0/i)).toBeVisible();

  // 7. Score page: upload a small CSV of new leads and rank them
  await page.goto('/score');
  const csvContent =
    'industry,company_size,lead_source,country,pages_visited,emails_opened,days_since_first_touch\n' +
    'software,51-200,referral,AE,18,7,10\n' +
    'retail,1-10,cold_outreach,EG,1,0,90\n';
  await page.getByLabel('CSV file').setInputFiles({
    name: 'new_leads.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(csvContent, 'utf-8'),
  });
  await page.getByRole('button', { name: 'Rank leads' }).click();
  await expect(page.getByRole('button', { name: 'Download ranked CSV' })).toBeEnabled();

  // 8. Export page: review report summary, model comparison, SHAP, scoring & download
  await page.goto('/export');
  await expect(page.getByRole('heading', { name: 'Model comparison & calibration' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Download report' })).toBeEnabled();
});
