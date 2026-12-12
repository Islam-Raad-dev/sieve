import { describe, expect, it } from 'vitest';
import { formatHistoricalConversionRate } from './EdaPage.jsx';

describe('Eda historical conversion rate', () => {
  it('formats an available rate', () => {
    expect(
      formatHistoricalConversionRate({ analysis_status: 'available', conversion_rate: 0.323 }),
    ).toBe('32.3%');
  });

  it('does not render suppressed or unavailable rates as zero', () => {
    expect(
      formatHistoricalConversionRate({ analysis_status: 'suppressed', conversion_rate: null }),
    ).toBe('Not available');
    expect(
      formatHistoricalConversionRate({ analysis_status: 'unavailable', conversion_rate: null }),
    ).toBe('Not available');
  });
});
