// Playwright E2E configuration for Sieve (T-036).
// Run locally once @playwright/test is installed:
//   npx playwright test
import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  timeout: 120_000,
  use: {
    baseURL: process.env.SIEVE_BASE_URL || 'http://localhost:5173',
    headless: true,
  },
});
